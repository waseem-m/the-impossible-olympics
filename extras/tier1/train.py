"""Prospective six-lane running PPO. Resume exactly at complete window checkpoints."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.distributions import DiagGaussianDistribution

from learning import chain
from tier1.lane import Lane
from tier1.common import (CORE, FORK, SEEDS, HERE, root, of_state, read, save, sha,
                          safe_write, source, stamp, store_state, versions, check_space)

torch.set_num_threads(1)
ROUNDS = {"cat": 2048, "biped": 3000}
SPANS = {"cat": 1, "biped": 5}
STEPS = {"cat": 400, "biped": 500}
SECTIONS = {"cat": 128, "biped": 150}
AUDIT = read(HERE/"evidence/audit.json")["running"]


def rate(body, arm, progress):
    if arm in FORK:
        return .00003 if body == "cat" else .00001
    elapsed = (1.-progress)*ROUNDS[body]
    if body == "cat":
        return .0003-.00027*max(0., (elapsed-512)/1536)
    return .0001-.00009*max(0., (elapsed-1000)/2000)


def settings(body, seed):
    return dict(n_steps=STEPS[body], batch_size=120 if body == "cat" else 150,
                n_epochs=10, gamma=1. if body == "cat" else .99, gae_lambda=.95,
                clip_range=.2, normalize_advantage=False, ent_coef=0., vf_coef=.5,
                max_grad_norm=.5, use_sde=False, target_kl=None, clip_range_vf=None,
                device="cpu", seed=seed)


def initial(body, arm, seed, parent=None, opponent=None, first=0):
    vec = DummyVecEnv([lambda i=i: Lane(body, arm, seed, i, opponent, first) for i in range(6)])
    opts = settings(body, seed)
    m = Runner("MlpPolicy", vec, learning_rate=lambda p: rate(body, arm, p), **opts,
               policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                                  activation_fn=torch.nn.Tanh, log_std_init=-.5,
                                  optimizer_kwargs=dict(eps=1e-5)))
    p = m.policy
    with torch.no_grad():
        for net in (p.mlp_extractor.policy_net, p.mlp_extractor.value_net):
            gauge = 17 if body == "cat" else 18
            net[0].weight[:, gauge:gauge+3].zero_()
    for k, v in opts.items():
        if k not in ("clip_range", "device"):
            assert getattr(m, k) == v
    assert m.n_envs == 6 and m.clip_range(.5) == .2 and m.device.type == "cpu"
    assert isinstance(p.action_dist, DiagGaussianDistribution) and not p.squash_output
    assert p.log_std.requires_grad and (p.log_std == -.5).all()
    assert p.optimizer.param_groups[0]["eps"] == 1e-5 and not p.optimizer.state
    if body == "cat" and arm in CORE:
        ref = AUDIT[f"{seed}_Blitz"]
        assert opts == ref["settings"] and of_state(p.state_dict()) == ref["init"]
    if arm in FORK:
        assert parent is not None and (arm == "T8") == (opponent is not None)
        p.load_state_dict(torch.load(parent, weights_only=True))
    else:
        assert parent is None and opponent is None
    m.body, m.arm = body, arm
    np.random.seed(seed+1000)
    torch.manual_seed(seed+2000)
    return m


def snapshot(m, i):
    numpy_rng = np.random.get_state()
    return dict(policy=m.policy.state_dict(), optimizer=m.policy.optimizer.state_dict(),
                updates=m._n_updates, step=i, torch_rng=torch.get_rng_state(),
                numpy_rng=[torch.from_numpy(numpy_rng[1].astype(np.int64)), *numpy_rng[2:]],
                totals=m.audit, origin=m.origin)


def restore(m, state):
    assert state["origin"] == m.origin
    m.policy.load_state_dict(state["policy"])
    m.policy.optimizer.load_state_dict(state["optimizer"])
    m.num_timesteps = state["step"]*6*m.n_steps
    m._n_updates, m.audit = state["updates"], state["totals"]
    torch.set_rng_state(state["torch_rng"])
    idx, *rest = state["numpy_rng"]
    np.random.set_state(("MT19937", idx.numpy().astype(np.uint32), *rest))


def account(m):
    lanes = m.env.envs
    poses, tapes, counts, falls, ends = map(np.array, zip(*(e.last for e in lanes)))
    a = m.audit
    a["poses"] = chain(a["poses"], poses)
    a["worlds"] = chain(a["worlds"], tapes)
    a["first"] = chain(a["first"], tapes[:, 0])
    a["falls"] += int(falls.sum())
    a["slots"] += len(lanes)
    a["switches"] += int(np.count_nonzero(np.diff(tapes, axis=1)))
    for j in range(4):
        a["used"][j] += int(counts[:, j].sum())
        a["unbroken"][j] += sum(int((w[:end] == j).sum()) for w, end in zip(tapes, ends))
    if m.arm in CORE:
        for j, k in enumerate((6, 0, 0, 0) if m.arm == "T1" else (3, 1, 1, 1)):
            assert ((tapes == j).sum(axis=0) == k).all()
    else:
        h = lanes[0].hz
        assert counts.sum(axis=0).tolist() == [78*h, 14*h, 14*h, 14*h]
        for i, w in enumerate(tapes):
            onset = int(np.flatnonzero(w)[0])
            a["starts"][int(w[onset])-1][onset//h-3] += 1
            a["early"] += int(ends[i] <= onset)


class Runner(sb.PPO):
    def train(self):
        i = self.num_timesteps//(self.n_steps*6)
        b = self.rollout_buffer
        if self.body == "cat":
            assert b.episode_starts[0].all() and not b.episode_starts[1:].any()
        if i % SPANS[self.body] == 0:
            account(self)
        assert np.isfinite(b.returns).all()
        t = time.monotonic()
        super().train()
        self.audit["optimizer_s"] += time.monotonic()-t
        assert self._n_updates == 10*i
        value = self.policy.optimizer.param_groups[0]["lr"]
        assert value == rate(self.body, self.arm, self._current_progress_remaining)
        if self.arm == "T1":
            g = 17 if self.body == "cat" else 18
            p = self.policy.mlp_extractor
            for net in [p.policy_net, p.value_net]:
                assert not net[0].weight[:, g:g+3].any()
        metrics = {k: float(self.logger.name_to_value["train/"+k])
                   for k in ("value_loss", "policy_gradient_loss", "clip_fraction", "std", "approx_kl")}
        assert np.isfinite(list(metrics.values())).all()
        self.audit["elapsed_s"] = self.before + time.monotonic()-self.started
        self.logs.append(dict(epoch=i, decisions=self.num_timesteps, rate=value,
                              reward=float(b.rewards.mean()), clip=float((abs(b.actions)>1).mean()),
                              resets=int(b.episode_starts.sum()), elapsed=self.audit["elapsed_s"], **metrics))
        if i in self.save_at:
            assert i % SPANS[self.body] == 0 and sum(self.audit["used"]) == self.num_timesteps
            self.persist(i)
        if i % 50 == 0 or i in (1, self.rounds):
            print(stamp(), i, self.num_timesteps, "decisions", round(self.audit["elapsed_s"], 1),
                  "seconds", round(self.num_timesteps/self.audit["elapsed_s"]), "per second", flush=True)

    def persist(self, i):
        check_space()
        d = self.path/f"block-{i:04d}"
        if d.exists():
            # Only interrupted, uncommitted blocks can reach this point.
            assert not (d/"complete.json").exists()
            d.rename(d.with_name(d.name+"-interrupted-"+str(time.time_ns())))
        d.mkdir()
        save(d/"updates.json", self.logs)
        self.logs = []
        files = {"updates.json": sha(d/"updates.json")}
        if i in self.ages:
            files["policy.pt"] = store_state(d/"policy.pt", self.policy.state_dict())
        safe_write(d/"resume.pt", lambda f: torch.save(snapshot(self, i), f))
        files["resume.pt"] = sha(d/"resume.pt")
        save(d/"complete.json", dict(epoch=i, totals=self.audit, files=files))


def receipt(body, arm, seed, folder, idx, parent, rival):
    names = ["tier1/"+s for s in ("train.py", "lane.py", "common.py", "PROTOCOL.md")]
    names += ["vendor/stable_baselines3/ppo/ppo.py", "live/pilots.py", "core/arena.py",
              "live/race20.py", "walk.py", "live/models/walker2d.xml",
              "vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml"]
    return dict(body=body, arm=arm, seed=seed, rounds=idx, setup=settings(body, seed),
                parent=sha(parent) if parent else None, adversary=rival,
                implementation=source(*names), versions=versions())


def fit(body, arm, seed, path, *, parent=None, rival=None, rival_hash=None, pilot=None,
        cut=None):
    assert (arm in CORE or arm in FORK) and (pilot or seed in SEEDS[body])
    if body == "cat" and arm == "T1" and not pilot:
        raise ValueError("Use the three exact archived Earth learners")
    assert not cut or pilot
    child = arm in FORK
    rounds = pilot or (400 if child else ROUNDS[body])
    actual_seed = seed+200000 if child else seed
    origin = receipt(body, arm, actual_seed, path, rounds, parent, rival_hash)
    path.mkdir(exist_ok=True, parents=True)
    if (path/"origin.json").exists():
        assert read(path/"origin.json") == origin
    else:
        save(path/"origin.json", origin)
    if (path/"done.json").exists():
        return read(path/"done.json")
    span = SPANS[body]
    ages = {rounds} if child or pilot else {rounds*i//4 for i in range(1, 5)}
    freq = span if pilot else (100 if child else SECTIONS[body])
    stops = ages | set(range(freq, rounds, freq))
    complete = [i for i in sorted(stops) if (path/f"block-{i:04d}/complete.json").is_file()]
    assert complete == sorted(stops)[:len(complete)]
    resume_at = complete[-1] if complete else 0
    m = initial(body, arm, actual_seed, parent, rival, resume_at//span)
    m.origin, m.save_at, m.rounds, m.ages = origin, stops, rounds, ages
    m.path, m.logs = path, []
    init = of_state(m.policy.state_dict())
    m.audit = dict(poses="", worlds="", first="", falls=0, slots=0, switches=0, used=[0]*4,
                   unbroken=[0]*4, starts=[[0]*9 for _ in range(3)], early=0,
                   elapsed_s=0., optimizer_s=0.)
    if resume_at:
        d = path/f"block-{resume_at:04d}"
        assert sha(d/"resume.pt") == read(d/"complete.json")["files"]["resume.pt"]
        restore(m, torch.load(d/"resume.pt", weights_only=True))
    m.before, m.started = m.audit["elapsed_s"], time.monotonic()
    if rounds > resume_at:
        if cut:
            # Mechanical test. Simulate failure at a normal window boundary without changing the LR.
            persist = m.persist
            def interrupt(i):
                persist(i)
                if i == cut:
                    raise InterruptedError("Deliberate checkpoint test")
            m.persist = interrupt
        m.learn((rounds-resume_at)*m.n_steps*6, log_interval=None, reset_num_timesteps=False)
    m.env.close()
    if body == "cat" and not child and not pilot:
        assert m.audit["poses"] == AUDIT[f"{seed}_Blitz"]["poses"]
        assert m.audit["first"] == AUDIT[f"{seed}_Atlas"]["first"]
    done = dict(init=init, final=of_state(m.policy.state_dict()), totals=m.audit,
                samples=m.num_timesteps, epochs=m._n_updates,
                optimizer_steps=m._n_updates*m.n_steps*6//m.batch_size,
                checkpoints={str(i): sha(path/f"block-{i:04d}/policy.pt") for i in sorted(ages)},
                origin=sha(path/"origin.json"), finished=stamp())
    assert m.num_timesteps == 6*m.n_steps*rounds
    save(path/"done.json", done)
    return done


def motor_dir(body, arm, seed):
    return root()/"motor"/body/f"{seed}-{arm}"


def checkpoint(body, arm, seed, age=None):
    age = age or (400 if arm in FORK else ROUNDS[body])
    if (body, arm) == ("cat", "T1"):
        fp = uri_cat(seed, age)
        expected = AUDIT[f"{seed}_Blitz"]["checkpoints"][str(age)]
    else:
        d = motor_dir(body, arm, seed)
        fp = d/f"block-{age:04d}/policy.pt"
        expected = read(d/"done.json")["checkpoints"][str(age)]
    assert sha(fp) == expected, fp
    return fp


def uri_cat(seed, age):
    from tier1.common import uri
    if (HERE/"parents"/f"earth-{seed}.pt").exists() and age == 2048:
        return HERE/"parents"/f"earth-{seed}.pt"
    return uri(f"{seed}_Blitz")/f"{age}.pt"


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("body", choices=SEEDS)
    a.add_argument("arm", choices=CORE)
    a.add_argument("seed", type=int)
    args = a.parse_args()
    fit(args.body, args.arm, args.seed, motor_dir(args.body, args.arm, args.seed))
