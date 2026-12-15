"""Small, independent development tasks. Never import or tune the main training study."""

import argparse
import csv
import json
import time
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np
import torch
from actors import actor, BASE

STEPS = {"swimmer": 256, "walker2d": 512}  # each round has 8 * 256 transitions
TRAIN_SEED = {"swimmer": 63021, "walker2d": 63022}
STAGES = ("initial", "half", "final")
DEV_KEYS = tuple(range(81001, 81011))


def reset_key(name, key):
    return int(
        np.random.SeedSequence([20261214, 61 if name == "swimmer" else 71, key]).generate_state(1)[0]
    )


class Trial(gym.Env):
    """Planar MuJoCo bodies, Gymnasium v1.3.0 model definitions, custom 12.8 s tasks."""

    def __init__(self, name, root_objective=False, survival=1.0):
        self.root_objective = root_objective
        self.survival = survival
        assert name in STEPS
        self.name = name
        self.pool = name == "swimmer"
        self.model = mj.MjModel.from_xml_path(str(BASE / "models" / (name + ".xml")))
        self.data = mj.MjData(self.model)
        self.dt = 4 * self.model.opt.timestep
        self.limit = round(12.8 / self.dt)
        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (9 if self.pool else 18,), dtype=np.float32
        )

    def obs(self):
        q, v = self.data.qpos, self.data.qvel
        x = np.empty(self.observation_space.shape, np.float32)
        if self.pool:
            x[:3], x[3:8] = q[2:], v
        else:
            x[:8], x[8:17] = q[1:], v.clip(-10, 10)
        x[-1] = 1.0 - self.t / self.limit
        return x

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        eps = 0.1 if self.pool else 0.005
        d.qpos[:] = m.qpos0 + self.np_random.uniform(-eps, eps, m.nq)
        d.qvel[:] = self.np_random.uniform(-eps, eps, m.nv)
        mj.mj_forward(m, d)
        self.t = 0
        self.x0, self.y0 = float(d.qpos[0]), float(d.qpos[1])
        self.com0 = float(d.subtree_com[1, 0])
        self.fallen = False
        return self.obs(), {}

    def step(self, u):
        d = self.data
        x = self.com if self.pool and not self.root_objective else float(d.qpos[0])
        d.ctrl[:] = u
        mj.mj_step(self.model, d, nstep=4)
        self.t += 1
        if self.pool:
            mj.mj_kinematics(self.model, d)
            mj.mj_comPos(self.model, d)
        v = ((self.com if self.pool and not self.root_objective else d.qpos[0]) - x) / self.dt
        if self.pool:
            reward = v - 1e-4 * float(u @ u)
        else:
            self.fallen = not (0.8 < d.qpos[1] < 2.0 and -1.0 < d.qpos[2] < 1.0)
            reward = v + self.survival * float(not self.fallen) - 0.001 * float(u @ u)
        return self.obs(), float(reward), self.fallen or self.t >= self.limit, False, {}

    @property
    def x(self):
        if self.pool and not self.root_objective:
            return self.com
        return float(self.data.qpos[0]) - self.x0

    @property
    def com(self):
        return float(self.data.subtree_com[1, 0]) - self.com0


def assess(name, out, root_objective=False, survival=1.0):
    rows = []
    env = Trial(name, root_objective, survival)
    for stage in ("passive",) + STAGES:
        policy = (
            actor(out / (stage + ".pt"))
            if stage != "passive"
            else lambda obs: np.zeros(env.model.nu, np.float32)
        )
        for key in DEV_KEYS:
            seed = reset_key(name, key)
            obs, _ = env.reset(seed=seed)
            effort = 0.0
            ret = 0.0
            for j in range(env.limit):
                u = policy(obs)
                obs, reward, end, _, _ = env.step(u)
                assert np.isfinite(obs).all() and np.isfinite(reward) and abs(u).max() <= 1.0
                ret += reward
                effort += float(u @ u)
                if end:
                    break
            rows.append(
                dict(
                    stage=stage,
                    key=key,
                    seed=seed,
                    metres=env.x,
                    com_m=env.com if env.pool else None,
                    seconds=env.t * env.dt,
                    fell=env.fallen,
                    total_return=ret,
                    mean_effort=effort / env.t,
                )
            )
    env.close()
    with (out / "starts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for stage in ("passive",) + STAGES:
        group = [r for r in rows if r["stage"] == stage]
        x = [r["metres"] for r in group]
        summary[stage] = dict(
            n=len(x),
            median_m=float(np.median(x)),
            range_m=[min(x), max(x)],
            median_seconds=float(np.median([r["seconds"] for r in group])),
            completed=sum(not r["fell"] for r in group),
            positive=sum(v > 0 for v in x),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return rows


def train(name, out, rounds=None, root_objective=False, survival=1.0):
    import stable_baselines3 as sb
    from stable_baselines3.common.vec_env import DummyVecEnv

    rounds = rounds or STEPS[name]
    assert rounds >= 2 and rounds % 2 == 0
    out.mkdir(parents=True, exist_ok=False)
    seed = TRAIN_SEED[name]
    config = dict(
        n_steps=256,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        learning_rate=3e-4,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        normalize_advantage=False,
        use_sde=False,
        target_kl=None,
        clip_range_vf=None,
        seed=seed,
        device="cpu",
    )
    manifest = dict(
        survival=survival,
        root_objective=root_objective,
        name=name,
        rounds=rounds,
        envs=8,
        transitions=rounds * 2048,
        method="Gaussian PPO",
        config=config,
        actor_critic=[64, 64],
        activation="Tanh",
        log_std_init=-0.5,
        adam_eps=1e-5,
        gymnasium=gym.__version__,
        mujoco=mj.__version__,
        torch=torch.__version__,
        numpy=np.__version__,
        sb3=sb.__version__,
        development_keys=DEV_KEYS,
    )
    (out / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")

    class Pilot(sb.PPO):
        def train(self):
            i = self.num_timesteps // 2048
            r = self.rollout_buffer
            assert np.isfinite(r.returns).all()
            mean = r.rewards.mean()
            clipped = (abs(r.actions) > 1).mean()
            super().train()
            s = self.logger.name_to_value
            stats = [
                s["train/" + key]
                for key in ("value_loss", "policy_gradient_loss", "clip_fraction", "std")
            ]
            assert np.isfinite(stats).all() and self._n_updates == 10 * i
            log.writerow([i, self.num_timesteps, time.monotonic() - start, mean, clipped, *stats])
            if i % 32 == 0:
                print(
                    name,
                    i,
                    self.num_timesteps,
                    float(mean),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if i in (rounds // 2, rounds):
                torch.save(self.policy.state_dict(), out / ("half.pt" if i < rounds else "final.pt"))

    vec = DummyVecEnv([lambda: Trial(name, root_objective, survival) for _ in range(8)])
    model = Pilot(
        "MlpPolicy",
        vec,
        **config,
        policy_kwargs=dict(
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            activation_fn=torch.nn.Tanh,
            log_std_init=-0.5,
            optimizer_kwargs=dict(eps=1e-5),
        )
    )
    assert model.n_envs == 8 and not model.normalize_advantage and not model.use_sde
    assert not model.policy.squash_output and model.clip_range(1.0) == 0.2
    torch.save(model.policy.state_dict(), out / "initial.pt")
    start = time.monotonic()
    with (out / "learning.csv").open("w", buffering=1) as f:
        log = csv.writer(f)
        log.writerow(
            "round steps seconds reward_per_step motor_clip value_loss policy_loss ppo_clip std".split()
        )
        model.learn(rounds * 2048, log_interval=None)
    vec.close()
    assess(name, out, root_objective, survival)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=list(STEPS))
    parser.add_argument("new_folder", type=Path)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--root-objective", action="store_true")
    parser.add_argument("--survival", type=float, default=1.0)
    args = parser.parse_args()
    train(args.name, args.new_folder, args.rounds, args.root_objective, args.survival)
