"""Frozen classroom biped. Inputs for the learner are assembled by inclusion."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import torch
import mujoco
import running as rn
from actors import BASE, actor

HERE = Path(__file__).resolve().parent
RECORD = HERE / "evidence"
OUT = HERE.parents[0] / "results/surprise"
ROSTER = BASE / "specialists/roster.json"
SWITCH = json.loads(ROSTER.read_bytes())["runners"]["all"]
PARENT = BASE / "specialists" / SWITCH["file"]
assert sha256(PARENT.read_bytes()).hexdigest() == SWITCH["sha256"]
assert SWITCH["source"] == "balance/steady/896"
LIMIT = 2500
HERTZ = 125
EVENTS = (*rn.EVENTS, "double")
NO_NOTICE = ("present", "dark")


def plan(event, key):
    """A shared clock draw for the three single changes. No observation of the key."""
    gen = np.random.default_rng([95213, key])
    if event == "earth":
        return ((0, 0),)
    if event == "mix":
        return ((0, 0),) + tuple(
            (i * 625 + int(gen.integers(-150, 151)), w)
            for i, w in enumerate((1, 2, 0), 1)
        )
    a = int(gen.integers(375, 876))
    if event == "double":
        # A held-back composition. Two impaired spells, briefly normal in between.
        b = a + 460
        return ((0, 0), (a, 3), (b, 0), (b + 280, 1 + key % 2), (b + 740, 0))
    return ((0, 0), (a, rn.WORLDS.index(event)), (a + int(gen.integers(625, 1001)), 0))


def environment(announced=False):
    e = rn.Run(dict(SWITCH["cfg"], disabled_warning=not announced, tallies=False))
    assert e.dt == 1 / HERTZ and e.limit == LIMIT and e.gain == 1
    assert e.core_width == 83 and e.observation_space.shape == (147,)
    return e


def reset(e, key, schedule):
    assert schedule[0] == (0, 0)
    assert all(a < b for (a, _), (b, _) in zip(schedule, schedule[1:]))
    assert schedule[-1][0] + 250 <= LIMIT
    e.reset(options={"key": key, "event": "earth"})
    e.plan = tuple(schedule)
    e.schedule = dict(schedule)
    assert e.t == e.w == 0
    return e.obs()


def body(o):
    # Only kinematics and clock. No use of world flags, triggered products,
    # announcements, simulator contacts, delivered motor torque or future states.
    return np.concatenate((o[..., :18], o[..., 83:91]), axis=-1)


def possibilities(b):
    """Every candidate uses the same current body, including the same real velocity."""
    assert b.shape[-1] == 26
    out = np.zeros((*b.shape[:-1], 4, 147), dtype=np.float32)
    out[..., :, :18] = b[..., None, :18]
    out[..., :, 83:91] = b[..., None, 18:]
    for i in range(3):
        out[..., i + 1, 18 + i] = rn.LEVELS[i + 1] - 1
        out[..., i + 1, 21 + 18*i:39 + 18*i] = b[..., :18]
        out[..., i + 1, 91 + 8*i:99 + 8*i] = b[..., 18:]
    return out


def write_csv(file, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def note(file, info):
    with file.open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    return dict(
        files={str(p.relative_to(HERE.parent)): sha(p) for p in (
            HERE / "course.py", Path(rn.__file__), Path(rn.WALK_XML),
            BASE / "actors.py", BASE / "pilots.py", ROSTER, PARENT,
        )},
        torch=str(torch.__version__), mujoco=mujoco.__version__, numpy=np.__version__,
    )


def state_digest(e):
    state = np.empty(mujoco.mj_stateSize(e.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(e.model, e.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    return sha256(state.tobytes()).hexdigest()


def measure(key, event, schedule, trace, fallen):
    """Freeze at the real last position. No post-fall forward velocity extrapolation."""
    k = len(trace) - 1
    assert k <= LIMIT and (k == LIMIT or fallen)
    a, b = (schedule[1][0], schedule[-1][0]) if len(schedule) > 1 else (625, 1500)
    x = lambda t: trace[min(k, t)]
    alive = lambda t: int(k > t or (k == t and not fallen))
    return dict(
        key=key, event=event, schedule=" ".join(f"{i}-{w}" for i, w in schedule),
        stop=k, finish=int(not fallen), metres=x(LIMIT),
        reaches=alive(a), survives=alive(a + 250), restored=alive(b), steady=alive(b + 250),
        pre=x(a) - x(a - 250), initial=x(a + 250) - x(a),
        interval=x(b) - x(a), recovery=x(b + 250) - x(b),
    )


def native(e, mode, event, key):
    schedule = plan(event, key)
    o = reset(e, key, schedule)
    predict = actor(PARENT)
    onset = schedule[1][0] if len(schedule) > 1 else LIMIT
    gate = onset - 250 if onset < LIMIT else LIMIT
    init = state_digest(e)
    path = sha256()
    early = prefix = None
    x = [e.x]
    while True:
        if mode in NO_NOTICE:
            options = possibilities(body(o))
            assert np.array_equal(options[e.w], o)
            u = predict(options[0] if mode == "dark" else o)
        else:
            assert mode == "announced"
            u = predict(o)
        path.update(u.tobytes())
        o, _, done, _, _ = e.step(u)
        x.append(e.x)
        path.update(e.data.qpos.tobytes())
        path.update(e.data.qvel.tobytes())
        if e.t == gate:
            early = path.hexdigest()
        if e.t == onset:
            prefix = path.hexdigest()
        if done:
            break
    return dict(
        mode=mode, **measure(key, event, schedule, x, e.fallen),
        start=init, early=early or path.hexdigest(), prefix=prefix or path.hexdigest(),
        whole=path.hexdigest(),
    )


def check_baselines(rows):
    assert len(rows) == 120
    lookup = {(r["key"], r["event"], r["mode"]): r for r in rows}
    for key in range(9501000, 9501008):
        for event in rn.EVENTS:
            a, p, d = [lookup[key, event, name] for name in ("announced", *NO_NOTICE)]
            for field in ("start", "schedule", "early"):
                assert a[field] == p[field] == d[field]
            assert p["prefix"] == d["prefix"]
            if event == "earth":
                assert a["whole"] == p["whole"] == d["whole"]
    for mode in ("announced", *NO_NOTICE):
        print(mode)
        for event in (*rn.EVENTS, "changes"):
            s = [r for r in rows if r["mode"] == mode and
                 (r["event"] != "earth" if event == "changes" else r["event"] == event)]
            print(event, sum(r["finish"] for r in s), len(s),
                  round(np.mean([r["metres"] for r in s]), 3), flush=True)


def probe(dest):
    dest.mkdir(parents=True, exist_ok=False)
    wall, cpu = time.monotonic(), time.process_time()
    env = [environment(), environment(True)]
    rows = []
    for key in range(9501000, 9501008):
        for event in rn.EVENTS:
            for mode in ("announced", *NO_NOTICE):
                rows.append(native(env[mode == "announced"], mode, event, key))
    for e in env:
        e.close()
    check_baselines(rows)
    path = dest / "runs.csv"
    write_csv(path, rows)
    note(dest / "receipt.json", dict(
        **provenance(), protocol=sha(HERE / "PROBE.md"), raw=sha(path),
        decisions=sum(r["stop"] for r in rows), worker_cpu=time.process_time() - cpu,
        wall=time.monotonic() - wall,
    ))


if __name__ == "__main__":
    import sys
    probe(Path(sys.argv[1]))
