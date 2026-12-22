"""Validation only. Rebuild the graduation rulings with MuJoCo's native transforms."""

import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from academy.analysis import save
from academy.environment import HOME, OUT
from academy.exam import trial
from academy.examine import PASSKEYS, SEEDS, ARMS
from academy.projection import Students
from academy.train import sha
from measure import judge

# Shared fields available from both the pilot CSV and the complete exam CSV.
SCALARS = (
    "success",
    "stop",
    "metres",
    "status",
    "jumps",
    "prefix",
    "fall",
    "hit",
    "off",
    "land",
    "peak",
    "apex",
)
BARS = ("cross", "passed", "hit", "jump", "off", "land", "check", "stable")


def rebuild(e, q):
    """Use collision contacts and global transforms. No planar endpoint formulas."""
    m = e.model
    v = mj.MjData(m)
    n = len(q)
    feet = set(map(int, e.feet))
    floor = np.zeros(n, bool)
    motion = np.empty((n, 3))
    gates = {m.geom(f"gate{j}").id: j for j in range(3)}
    assert gates == e.gates
    contact = {}
    for i, state in enumerate(q):
        v.qpos[:] = state
        mj.mj_fwdPosition(m, v)
        for j in range(v.ncon):
            a, b = map(int, v.contact[j].geom)
            if (a == e.fid and b in feet) or (b == e.fid and a in feet):
                floor[i] = True
            for item in (a, b):
                if item in gates:
                    contact.setdefault(gates[item], i)
        # Project the native capsule half axes onto the ground normal and
        # the race direction. Both ends, including the round caps, must pass.
        motion[i] = (
            np.min(v.geom_xpos[e.ids, 2] - abs(v.geom_xmat[e.ids, 8]) * e.halves - e.radii),
            v.geom_xpos[e.ids[0], 2],
            np.min(v.geom_xpos[e.ids, 0] - abs(v.geom_xmat[e.ids, 2]) * e.halves - e.radii),
        )
    passages = []
    for j, (x, h) in enumerate(e.bars):
        geom = m.geom(f"gate{j}")
        assert abs(geom.pos[0] - x) < 1e-10 and abs(2 * geom.size[2] - h) < 1e-10
        times = np.flatnonzero(motion[:, 2] > geom.pos[0] + geom.size[0])
        if times.size:
            passages.append((j, int(times[0])))
    # Original solver contacts include RK4 stages, even when absent at endpoints.
    native = SimpleNamespace(
        model=m,
        x0=0.0,
        contacts=e.contacts,
        passages=passages,
        bars=e.bars,
        impacts=e.impacts,
        cat=False,
        fallen=e.fallen,
    )
    return judge(native, q, motion[:, 0], motion[:, 1], floor, list(contact.items()))


def verify_policy(job):
    seed, arm, path, keys, expected, source = job
    digest = sha256()
    disagreements = []
    counts = dict(
        starts=0,
        poses=0,
        bars=0,
        passes=0,
        native_passes=0,
        jumps=0,
        native_jumps=0,
        terminal_differences=0,
        pass_differences=0,
        jump_differences=0,
        hit_differences=0,
        timing_differences=0,
    )
    for k, row in zip(keys, expected, strict=True):
        result, bars, e = trial(path, "race", k)
        q = e.trace[: result["stop"] + 1]
        assert k == int(row["key"]) and row["arm"] == arm and int(row["seed"]) == seed
        # Packed values keep five decimal places for these continuous measurements.
        # Treat signed and unsigned zero as equal when checking the publication.
        bad = {}
        for x in SCALARS:
            saved = row[x] if x == "status" else float(row[x])
            if saved != result[x]:
                bad[x] = [saved, result[x]]
        counts["terminal_differences"] += int(bool(bad))
        digest.update(len(q).to_bytes(4, "little"))
        digest.update(q.tobytes())
        native = rebuild(e, q)
        assert len(native) == len(bars) == 3
        clean = int(q[-1, 0] >= 24.0 and result["fall"] < 0 and all(b["jump"] for b in native))
        counts["starts"] += 1
        counts["poses"] += len(q)
        counts["passes"] += result["success"]
        counts["native_passes"] += clean
        counts["pass_differences"] += int(clean != result["success"])
        for a, b in zip(bars, native, strict=True):
            counts["bars"] += 1
            counts["jumps"] += a["jump"]
            counts["native_jumps"] += b["jump"]
            counts["jump_differences"] += int(a["jump"] != b["jump"])
            counts["hit_differences"] += int((a["hit"] >= 0) != (b["hit"] >= 0))
            diffs = {x: [a[x], b[x]] for x in BARS if a[x] != b[x]}
            if diffs:
                bad["bar_" + str(a["bar"])] = diffs
                counts["timing_differences"] += int(
                    any(x in diffs for x in ("cross", "hit", "passed", "land", "off", "check"))
                )
        if bad or clean != result["success"]:
            disagreements.append(dict(seed=seed, arm=arm, key=k, differences=bad))
    return dict(
        arm=arm, seed=seed, checkpoint=source, **counts, trace=digest.hexdigest()
    ), disagreements


def finalists(rows, seed, *, per_seed):
    """Normalize the two source formats after the enclosing file is authenticated."""
    for row in rows:
        if per_seed:
            # A confirm shard encodes the student once in the filename and
            # checkpoint receipts. Reject a conflicting explicit ID.
            if int(row.get("seed", seed)) != seed:
                raise ValueError("Row and exam seed disagree")
            if int(row["unit"]) != 128:
                continue
        elif int(row["seed"]) != seed or int(row.get("unit", 128)) != 128:
            continue
        if row["skill"] == "race":
            yield dict(row, seed=seed)


def jobs(group, seeds):
    if group not in ("confirm", "rate22"):
        raise ValueError("Choose the primary or the selected pilot group")
    for s in seeds:
        if group == "rate22":
            path = OUT / "eval22.csv"
            keys = range(321000, 321024)
            slot = 128
        else:
            path = OUT / "confirm-exams" / f"{s}.csv"
            keys = PASSKEYS
            slot = 384
            hashes = json.loads(path.with_suffix(".json").read_text())
            assert sha(path) == hashes[path.name]
        with path.open() as f:
            data = list(finalists(csv.DictReader(f), s, per_seed=group == "confirm"))
        assert len(data) == len(keys) * len(ARMS)
        for a in ARMS:
            policy = OUT / group / f"{a}-{s}" / f"{slot}.pt"
            stamp = sha(policy)
            if group == "confirm":
                assert hashes[str(policy.relative_to(OUT))] == stamp
            students = [r for r in data if r["arm"] == a]
            assert [int(row["key"]) for row in students] == list(keys)
            yield s, a, policy, keys, students, stamp


def export(dest, tasks, workers):
    dest.mkdir(exist_ok=False, parents=True)
    reports = []
    errors = []
    with get_context("fork").Pool(workers) as pool:
        for summary, bad in pool.imap(verify_policy, tasks):
            reports.append(summary)
            errors.extend(bad)
            print(
                summary["seed"],
                summary["arm"],
                summary["starts"],
                "checks,",
                len(bad),
                "flags",
                flush=True,
            )
    save(dest / "graduation.csv", reports)
    with (dest / "flags.json").open("x") as f:
        json.dump(errors, f, indent=2)
        f.write("\n")
    print("Checked", sum(r["poses"] for r in reports), "poses,", len(errors), "disagreements")


def reenact(dest, workers, seeds):
    """Recheck the original graduation exam from public means and compact measurements."""
    with (HOME / "evidence/umpire/graduation.csv").open() as f:
        saved = {(r["seed"], r["arm"]): r for r in csv.DictReader(f) if int(r["seed"]) in seeds}
    with np.load(HOME / "evidence/confirm.npz", allow_pickle=False) as z:
        a = z["exam"]
        race = list(z["skills"]).index("race")
        states = list(z["status"])
        r = a[(a["skill"] == race) & (a["unit"] == 128)]
    assert len(saved) == len(set(seeds)) * len(ARMS)
    with ExitStack() as stack:
        todo = []
        for seed in seeds:
            cohort = stack.enter_context(Students(seed=seed))
            for j, name in enumerate(ARMS):
                src, proof = cohort.source(name, 128)
                records = []
                for row in r[(r["arm"] == j) & (r["seed"] == seed)]:
                    d = {x: row[x].item() for x in (*SCALARS, "key", "seed")}
                    d["arm"] = name
                    d["status"] = states[d["status"]]
                    for key in ("peak", "apex"):
                        d[key] = round(d[key], 5)
                    records.append(d)
                todo.append((cohort.seed, name, src, PASSKEYS, records, proof["source_sha256"]))
        export(dest, todo, workers)
    with (dest / "graduation.csv").open() as f:
        reproduced = {(r["seed"], r["arm"]): r for r in csv.DictReader(f)}
    assert reproduced == saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--published", action="store_true")
    options = p.parse_args()
    if options.seeds and (not options.published or len(set(options.seeds)) != len(options.seeds)):
        p.error("Use distinct seed numbers with --published")
    if options.published:
        reenact(options.output, options.workers, options.seeds or SEEDS)
    else:
        batch = jobs("rate22", (3201, 3202)) if options.pilot else jobs("confirm", SEEDS)
        export(options.output, list(batch), options.workers)
