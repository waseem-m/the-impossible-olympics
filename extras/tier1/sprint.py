"""Nine ordinary events, frozen parent selection, and complete conditional timing tables."""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import argparse
import math

import numpy as np
from actors import actor
from tier1.common import (EVENTS, GRID, HZ, SEEDS, HERE, CORE, FORK, root, read, save, sha,
                          stamp, safe_write)
from tier1.lane import Lane, schedule
from tier1.train import checkpoint, ROUNDS

SPLITS = dict(dev=(6210000, 24), selection=(6220000, 16), ordinary=(6230000, 96),
              fit=(6240000, 192), practice=(6250000, 48), test=(6260000, 96))
DYNAMIC = EVENTS[4:]
SINGLE = DYNAMIC[:3]


def block(name):
    start, n = SPLITS[name]
    return range(start, start+n)


def directory(body, seed):
    assert seed in SEEDS[body]
    return root()/"running"/body/str(seed)


def key_digest(e):
    return sha256(np.ascontiguousarray(e.initial).tobytes()).hexdigest()


def heat(e, act, k, event, *, onset=None, rival=None, record=False, observe=False):
    """x is displacement from the actual perturbed reset. Cuts include exactly [0,t)."""
    tape, a, b = schedule(e.body, k, event, onset)
    law = SINGLE.index(event)+1 if event in SINGLE else None
    slot = -1
    if rival is not None:
        assert onset is None and law
        tape.fill(0)
    o, _ = e.reset(options=dict(tape=tape, key=k))
    start = key_digest(e)
    x = np.empty(e.n+1)
    x[0] = credit = 0.
    inversions = 0
    states = {}
    if record:
        poses = [e.data.qpos.copy()]
    while True:
        if e.t in e.arrivals:
            j = e.arrivals[e.t]
            if observe and e.t <= a:
                physical = np.r_[e.data.qpos, e.data.qvel, e.data.qacc_warmstart]
                states[j] = (o[:17].copy(), sha256(physical.tobytes()).hexdigest())
            if rival is not None and slot == -1:
                if j == 8 or rival(o[:17], law, j):
                    slot, a, b = j, e.t, e.t+7*e.hz
                    tape[a:b] = law
                    e.world(law)
                    o = e.obs()
        o, _, stop, _, _ = e.step(act(o))
        if record:
            poses.append(e.data.qpos.copy())
        x[e.t] = e.x
        inverse = math.cos(e.data.qpos[2]) < 0
        dx = x[e.t]-x[e.t-1]
        credit += min(dx, 0.) if inverse else dx
        inversions += int(inverse)
        if stop:
            break
    if rival is not None and slot < 0:
        slot = 8
        a, b = GRID[slot]*e.hz, (GRID[slot]+7)*e.hz
        tape[a:b] = law
    x[e.t+1:] = x[e.t]
    assert np.isfinite(x).all() and b+2*e.hz <= e.n and credit <= x[-1]+1e-9
    assert not e.fallen or not e.cat
    exposed = np.bincount(tape[:e.t], minlength=4)
    plan = np.bincount(tape, minlength=4)
    if event in DYNAMIC:
        assert plan[0] == 13*e.hz
        assert sum(exposed[1:]) == min(7*e.hz, max(e.t-a, 0))
    t = 2*e.hz
    result = dict(key=k, event=event, start=start, commands=e.t, metres=float(x[-1]),
                  survive=int(not e.fallen), time=e.t/e.hz, credited=float(credit),
                  inverted=inversions/e.hz, onset=a/e.hz, at_a=float(x[a]),
                  at_a2=float(x[a+t]), at_b=float(x[b]), at_b2=float(x[b+t]),
                  response=float(x[a+t]-x[a]), recovery=float(x[b+t]-x[b]),
                  reached=int(e.t > a), restored=int(e.t > b), plan=plan.tolist(),
                  applied=exposed.tolist(), trace=sha256(x.tobytes()).hexdigest())
    if record:
        return result, np.stack(poses), tape.copy()
    if observe:
        return result, states
    return result


def panel(body, path, keys, events=EVENTS, rival=None):
    runner, env = actor(path), Lane(body)
    scores = []
    for key in keys:
        batch = [heat(env, runner, key, event, rival=rival) for event in events]
        assert len({r["start"] for r in batch}) == 1
        scores.extend(batch)
    env.close()
    return scores


def cached_panel(body, path, target, split, events=EVENTS, rival=None):
    if not target.exists():
        begin = monotonic()
        scores = panel(body, path, block(split), events, rival)
        save(target, dict(athlete=sha(path), split=split, races=len(scores),
                          seconds=monotonic()-begin, commands=sum(r["commands"] for r in scores),
                          rows=scores, engine=sha(__file__)))
    batch = read(target)
    assert batch["athlete"] == sha(path) and batch["split"] == split
    assert [(r["key"], r["event"]) for r in batch["rows"]] == [
        (k, e) for k in block(split) for e in events]
    return batch["rows"]


def measure(body, seed, path, d, split):
    """Obtain one response for every action from reset. No interpolation after falls."""
    d.mkdir(parents=True, exist_ok=True)
    act, e = actor(path), Lane(body)
    keys = block(split)
    proofs = []
    # Short independent, immutable portions for inexpensive restarts.
    for first in range(keys.start, keys.stop, 12):
        f = d/f"{split}-{first}.npz"
        receipt = f.with_suffix(".json")
        if not receipt.exists():
            t0 = monotonic()
            scores, readouts, alive, commands = [], [], [], 0
            starts = []
            for k in range(first, min(keys.stop, first+12)):
                outcomes, raw, flags, hashes = [], np.zeros((9, 17), "f"), np.zeros(9, bool), {}
                poses = set()
                for event in SINGLE:
                    options = []
                    for j, t in enumerate(GRID):
                        r, states = heat(e, act, k, event, onset=t, observe=True)
                        assert len(states) == min(j+1, sum(r["commands"] > u*e.hz for u in GRID))
                        commands += r["commands"]
                        poses.add(r["start"])
                        for z, (obs, fingerprint) in states.items():
                            if z in hashes:
                                assert hashes[z] == fingerprint and np.array_equal(obs, raw[z])
                            raw[z], flags[z], hashes[z] = obs, True, fingerprint
                        options.append([r[x] for x in ("metres", "survive", "time", "recovery", "credited",
                                                      "inverted", "at_a", "at_b", "at_b2")]+[r["applied"][SINGLE.index(event)+1]])
                    outcomes.append(options)
                assert len(poses) == 1
                starts.append(poses.pop())
                z = np.array(outcomes)
                if not flags.all():
                    # A failed athlete cannot move after an unissued command.
                    inactive = z[:, ~flags, 0]
                    assert np.ptp(inactive) == 0 and (z[:, ~flags, -1] == 0).all()
                scores.append(z)
                readouts.append(raw)
                alive.append(flags)
            arrays = dict(scores=np.array(scores), sensors=np.array(readouts), active=np.array(alive),
                          resets=np.array(starts), keys=np.arange(first, first+len(scores)))
            if f.exists():  # Lost power between data sync and receipt. Compare rather than replace.
                with np.load(f) as z:
                    assert all(np.array_equal(z[k], v) for k, v in arrays.items())
            else:
                safe_write(f, lambda dst: np.savez_compressed(dst, **arrays))
            save(receipt, dict(file=f.name, body=body, seed=seed, athlete=sha(path), engine=sha(__file__),
                               sha256=sha(f), commands=commands, races=len(scores)*27,
                               seconds=monotonic()-t0))
            print(stamp(), body, seed, split, first, commands, flush=True)
        proof = read(receipt)
        assert sha(f) == proof["sha256"] and sha(path) == proof["athlete"]
        proofs.append(proof)
    e.close()
    if not (d/f"{split}.json").exists():
        save(d/f"{split}.json", dict(shards=proofs, split=split, athlete=sha(path)))


def table(d, split):
    evidence = read(d/f"{split}.json")
    rows = {}
    for proof in evidence["shards"]:
        f = d/proof["file"]
        assert sha(f) == proof["sha256"] and evidence["athlete"] == proof["athlete"]
        with np.load(f, allow_pickle=False) as z:
            for k in z.files:
                rows.setdefault(k, []).append(z[k])
    result = {k: np.concatenate(parts, axis=0) for k, parts in rows.items()}
    assert np.array_equal(result["keys"], list(block(split)))
    x = result["scores"]
    assert x.shape == (len(block(split)), 3, 9, 10) and np.isfinite(x).all()
    assert np.allclose(x[..., 8]-x[..., 7], x[..., 3], rtol=0., atol=1.e-9)
    return result


def rank_parent(body, seed):
    d = directory(body, seed)/"choice"
    if (d/"selection.json").exists():
        return
    candidates = []
    for i in range(1, 5):
        age = i*ROUNDS[body]//4
        fp = checkpoint(body, "T6", seed, age)
        scores = cached_panel(body, fp, d/f"{age}-selection.json", "selection", DYNAMIC+("earth",))
        candidates.append(dict(age=age, actor=sha(fp),
                               distance=float(np.mean([r["metres"] for r in scores if r["event"] in DYNAMIC])),
                               earth=float(np.mean([r["metres"] for r in scores if r["event"] == "earth"]))))
    candidates.sort(key=lambda r: (-r["distance"], -r["earth"], r["age"]))
    selected = None
    for item in candidates:
        age = item["age"]
        fp = checkpoint(body, "T6", seed, age)
        cases = cached_panel(body, fp, d/f"{age}-dev.json", "dev", DYNAMIC+("earth",))
        earth = [r for r in cases if r["event"] == "earth"]
        item.update(reach3=sum(r["time"] > 3 for r in earth), reach11=sum(r["time"] > 11 for r in earth),
                    home=float(np.mean([r["metres"] for r in earth])),
                    changes=float(np.mean([r["metres"] for r in cases if r["event"] in DYNAMIC])))
        if item["reach3"] < 18 or item["home"] < 20 or item["changes"] < 12 or item["reach11"] < 12:
            continue
        bank = d/f"age-{age}"
        measure(body, seed, fp, bank, "dev")
        tab = table(bank, "dev")
        assert int(tab["active"][:, -1].sum()) == item["reach11"]
        item["spread"] = float(np.ptp(tab["scores"][..., 0], axis=-1).mean())
        if item["spread"] >= .75:
            selected = age
            break
    decision = dict(chosen=selected, ranked=candidates, completed=stamp(), rules=sha(HERE/"PROTOCOL.md"))
    save(d/"selection.json", decision)
    print("T6 age", selected)


def parent(body, seed):
    decision = read(directory(body, seed)/"choice/selection.json")
    age = decision["chosen"]
    if age is None:
        return None
    fp = checkpoint(body, "T6", seed, age)
    assert sha(fp) == next(x["actor"] for x in decision["ranked"] if x["age"] == age)
    return fp


def practice(body, seed):
    path = parent(body, seed)
    if path:
        for split in ("fit", "practice"):
            measure(body, seed, path, directory(body, seed)/"bank", split)


def grade(body, seed, arm):
    d = directory(body, seed)
    selected = parent(body, seed)
    if arm in FORK and selected is None:
        return
    if arm == "parent":
        if selected is None or selected == checkpoint(body, "T6", seed):
            return
        path = selected
    else:
        path = checkpoint(body, arm, seed)
    cached_panel(body, path, d/"final"/(arm+".json"), "ordinary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", choices=SEEDS)
    p.add_argument("seed", type=int)
    p.add_argument("command", choices=("rank", "table", *CORE, *FORK, "parent"))
    a = p.parse_args()
    if a.command == "rank":
        rank_parent(a.body, a.seed)
    elif a.command == "table":
        practice(a.body, a.seed)
    else:
        grade(a.body, a.seed, a.command)
