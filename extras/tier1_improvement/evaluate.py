"""Matched frozen and development scoring with the unchanged Tier 1 Earth judge."""
from hashlib import sha256
import math

import mujoco as mj
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer

from actors import actor
from archive_store import workspace
from athlete_audit.benchmark import ROOT, geometry_hash, reader
from tier1.common import read, sha
from tier1.lane import Lane
from tier1.sprint import heat
from tier1_improvement.fit import ACTOR, REG, model_for

PREFLIGHT = ("biped-running 86201-T1", "biped-running 86202-T1", "biped-running 86203-T1",
             "Leap", "horizon/fast/256", "Tempo", "Switch")
REFERENCES = PREFLIGHT + ("Flux", "length/usual0/4096", "horizon/wide/1536")


def references():
    source = workspace()/"artifacts/athlete-audit-v1/registration.json"
    result = {}
    for row in read(source)["records"]:
        for alias in [row, *row["aliases"]]:
            name = alias["name"]
            if name not in REFERENCES:
                continue
            if name in result:
                raise ValueError(f"Ambiguous frozen athlete {name}")
            path = ROOT/row["path"]
            assert sha(path) == row["checksum"]
            result[name] = {k: row[k] for k in ("path", "checksum", "schema", "recipe", "view",
                                                "body", "lifetime", "source")}
            if name == "horizon/fast/256":
                result[name]["recipe"] = {**row["recipe"], "clock_floor": .5}
    assert set(result) == set(REFERENCES)
    return result


def tensors(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    weights = [(data[ACTOR[i]], data[ACTOR[i+1]]) for i in range(0, len(ACTOR), 2)]
    def mean(observation):
        out = torch.from_numpy(observation)[None]
        for i, (w, b) in enumerate(weights):
            out = torch.nn.functional.linear(out, w, b)
            if i < 2:
                out = out.tanh()
        return out[0].numpy()
    scale = data["log_std"].exp().numpy() if "log_std" in data else None
    return mean, scale


def race(path, record, key, event="earth", stochastic=False, inspect=False, substeps=False):
    env = Lane("biped")
    get_obs = None
    commands, efforts, loads, feet, groups = [], [], [], [], []
    on_substep = []
    apply_step = mj.mj_step
    noise = np.random.default_rng([86177, key])
    mean, scale = tensors(path) if inspect else (None, None)
    frozen = actor(path)
    force = np.zeros(6)
    floor = env.model.geom("floor").id
    foot_ids = {env.model.geom(name).id for name in ("foot_geom", "foot_left_geom")}
    physics = None

    def detailed_step(model, data, nstep=1):
        for j in range(nstep):
            apply_step(model, data)
            z, pitch = data.qpos[1:3]
            if not (.8 < z < 2 and -1 < pitch < 1):
                on_substep.append((env.t*env.skip+j+1)*model.opt.timestep)

    def command(native_obs):
        nonlocal get_obs, physics
        if get_obs is None:
            physics = geometry_hash(env)
            get_obs = env.obs if record["schema"] == "tier1" else reader(record, env, 20, running=True)[0]
        obs = native_obs if record["schema"] == "tier1" else get_obs()
        if not inspect:
            return frozen(obs)
        raw = mean(obs)
        if stochastic:
            if scale is None:
                raise ValueError(f"No original Gaussian scale in {path.name}")
            raw = raw + scale * noise.standard_normal(6).astype("f")
        bounded = raw.clip(-1, 1)
        if not stochastic:
            assert np.array_equal(bounded, frozen(obs))
        load, foot_mask = 0., 0
        contacts = env.data.contact
        for i in range(env.data.ncon):
            contact = contacts[i]
            a, b = contact.geom
            if floor not in (a, b):
                continue
            other = b if a == floor else a
            if other in foot_ids:
                mj.mj_contactForce(env.model, env.data, i, force)
                load += float(max(force[0], 0))
                foot_mask = 1
        commands.append(raw.copy())
        efforts.append((env.drive[env.w] * bounded).copy())
        loads.append(load)
        feet.append(foot_mask)
        groups.append((env.w, foot_mask, env.t))
        return bounded

    try:
        if substeps:
            mj.mj_step = detailed_step
        summary, poses, tape = heat(env, command, key, event, record=True)
        x = poses[:, 0] - poses[0, 0]
        result = dict(**summary, physics=physics, tape=sha256(tape.tobytes()).hexdigest(),
                      d2=float(x[min(250, len(x)-1)]), d5=float(x[min(625, len(x)-1)]),
                      pitch_rms=float(np.sqrt(np.mean(poses[:251, 2]**2))),
                      early_fall_2=int(not summary["survive"] and summary["time"] <= 2),
                      early_fall_5=int(not summary["survive"] and summary["time"] <= 5))
        if inspect:
            arr = np.asarray(commands)
            effort = np.asarray(efforts)
            saturated = np.abs(arr) >= 1
            groups = np.asarray(groups)
            panel = []
            for law, contact in sorted({tuple(i[:2]) for i in groups}):
                rows = (groups[:, 0] == law) & (groups[:, 1] == contact)
                panel.append(dict(law=int(law), support=int(contact), n=int(rows.sum()),
                                  saturated=saturated[rows].sum(axis=0).tolist(),
                                  positive=(effort[rows] > 0).sum(axis=0).tolist(),
                                  effort=np.abs(effort[rows]).sum(axis=0).tolist()))
            tail = saturated[-125:] if not summary["survive"] else saturated[:0]
            chunks = []
            for begin in range(0, len(arr), 125):
                raw = arr[begin:begin+125]
                delivered = effort[begin:begin+125]
                chunks.append(dict(second=begin//125, commands=len(raw),
                                   bound=(np.abs(raw) >= 1).sum(axis=0).tolist(),
                                   signed_effort=delivered.sum(axis=0).tolist(),
                                   abs_effort=np.abs(delivered).sum(axis=0).tolist()))
            result.update(sigma=None if scale is None else scale.tolist(),
                          bound=saturated.sum(axis=0).tolist(), bound_tail=tail.sum(axis=0).tolist(),
                          tail_n=len(tail), repeated=int((saturated[1:] & saturated[:-1]).any()),
                          contact_rate=float(np.mean(feet)), contact_force=float(np.mean(loads)),
                          pitch_rate_rms=float(np.sqrt(np.mean(np.diff(poses[:251, 2])**2))/.008),
                          height=float(poses[:, 1].mean()), groups=panel, seconds=chunks,
                          first_substep_cross=on_substep[0] if on_substep else None)
        return result
    finally:
        if substeps:
            mj.mj_step = apply_step
        env.close()


def score_job(job):
    name, path, record, keys = job
    return name, [race(path, record, key) for key in keys]


def probe_job(job):
    name, record, key, event, stochastic = job
    path = ROOT/record["path"]
    substeps = event == "earth" and not stochastic and key in REG["preflight_keys"][:2]
    row = race(path, record, key, event, stochastic, inspect=True, substeps=substeps)
    if substeps:
        reference = race(path, record, key)
        assert row["start"] == reference["start"] and row["trace"] == reference["trace"]
        row["comparison_commands"] = reference["commands"]
    return dict(name=name, stochastic=stochastic, substeps=substeps, **row)


def check_ppo():
    """Known GAE residuals and a real dummy-vector terminal without fitting."""
    model = model_for(REG["A_seeds"][0], .998, .995, "fresh")
    try:
        policy = model.policy
        obs = model.env.reset()
        torch.manual_seed(8441)
        with torch.no_grad():
            raw, value, logp = policy(torch.as_tensor(obs))
            dist = policy.get_distribution(torch.as_tensor(obs))
            mean, scale = dist.distribution.loc, dist.distribution.scale
            manual = (-.5*((raw-mean)/scale)**2 - scale.log() - .5*math.log(2*math.pi)).sum(1)
            torch.testing.assert_close(manual, logp)
            assert torch.isfinite(value).all()
        raw_np = raw.numpy()
        delivered = raw_np.clip(-1, 1)
        assert np.any(raw_np != delivered)
        lane = model.env.envs[0]
        model.env.step(delivered)
        np.testing.assert_array_equal(lane.data.ctrl, delivered[0])
        lane.t = lane.n - 1
        lane.counts[:] = [lane.t, 0, 0, 0]
        _, _, done, info = model.env.step(np.zeros_like(delivered))
        assert done[0] and not info[0]["TimeLimit.truncated"] and "terminal_observation" in info[0]
        lane.data.qpos[1] = .5
        _, _, done, info = model.env.step(np.zeros_like(delivered))
        assert done[0] and not info[0]["TimeLimit.truncated"]

        buffer = RolloutBuffer(3, model.observation_space, model.action_space,
                               device="cpu", gamma=.998, gae_lambda=.995, n_envs=1)
        buffer.rewards[:, 0] = [2, 3, 4]
        buffer.values[:, 0] = [.5, .6, .7]
        buffer.episode_starts[:, 0] = [1, 0, 1]
        buffer.compute_returns_and_advantage(torch.tensor([.8]), np.array([False]))
        expected = [2+.998*.6-.5 + .998*.995*(3-.6), 3-.6, 4+.998*.8-.7]
        np.testing.assert_allclose(buffer.advantages[:, 0], expected, rtol=1e-6)
        return dict(manual_gae=expected, actual_gae=buffer.advantages[:, 0].tolist(),
                    raw=raw_np.tolist(), delivered=delivered.tolist(), logp=logp.tolist(),
                    sanity_commands=18)
    finally:
        model.env.close()


def parity(record):
    """Compare the SB3 warm actor and its native reader along two real Earth paths."""
    model = model_for(REG["C_seeds"][0], .99, .95, "warm", record)
    env = model.env.envs[0]
    frozen = actor(ROOT/record["path"])
    probe_rng = np.random.default_rng(7811)
    seen = 0
    try:
        for key in REG["preflight_keys"][:2]:
            env.reset(options=dict(tape=np.zeros(env.n, dtype=np.int8), key=key))
            native, _ = reader(record, env, 20, running=True)
            for _ in range(env.n):
                observation = env.obs()
                np.testing.assert_array_equal(observation, native())
                expected = frozen(native())
                actual = model.predict(observation, deterministic=True)[0]
                np.testing.assert_array_equal(actual, expected)
                seen += 1
                _, _, done, _, _ = env.step(expected)
                if done:
                    break
        assert not model.policy.optimizer.state
        return dict(commands=seen, input_width=env.observation_space.shape[0],
                    log_sigma=model.policy.log_std.detach().tolist())
    finally:
        model.env.close()


def archived():
    root = workspace()/"olympic-tier1/extras/results/artifacts/tier1-v1/motor/biped"
    keys = ("clip", "approx_kl", "clip_fraction", "value_loss", "std")
    data = []
    for seed in (86201, 86202, 86203):
        path = root/f"{seed}-T1"
        verify = read(path/"done.json")
        for age in (150, 750, 1500, 2250, 3000):
            folder = path/f"block-{age:04}"
            receipt = read(folder/"complete.json")
            p = folder/"updates.json"
            assert sha(p) == receipt["files"]["updates.json"]
            batch = read(p)
            data.append(dict(seed=seed, age=age, parent_decisions=verify["samples"],
                             **{k: float(np.mean([row[k] for row in batch])) for k in keys}))
    return data
