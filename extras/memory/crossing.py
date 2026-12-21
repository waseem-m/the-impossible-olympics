"""Paired changes to bar 2 on the original, published development exams.

Every intervention is re-integrated from reset. Never change the cached track.
"""
import argparse
import copy
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np

from actors import actor
from academy.analysis import save
from academy.environment import HOME, Lesson, layout, track
from academy.exam import adjudicate, first, geometry
from academy.examine import PASSKEYS, SEEDS
from academy.projection import Students
from academy.train import sha

COHORT = ("academy", "direct")
CONDITIONS = ("solid", "projected", "empty", "12-12", "12-32", "32-12", "32-32")
GHOST = ("projected", "empty")


@lru_cache(maxsize=24)
def projected(bars):
    original = track(bars)
    m = copy.copy(original)
    i = m.geom("gate1").id
    m.geom_contype[i] = m.geom_conaffinity[i] = 0
    assert original.geom_contype[i] == original.geom_conaffinity[i] == 1
    assert m.geom_contype[i] == m.geom_conaffinity[i] == 0
    return m


def first_failure(row, jumps, q):
    p = row["prefix"]
    if p == 3:
        return ("pass" if row["success"] else
                "after_last_fall" if row["fall"] >= 0 else "after_last_timeout"), row["stop"]
    b = jumps[p]
    if b["hit"] >= 0:
        return "collision", b["hit"]
    if b["cross"] < 0:
        return "before_crossing", row["stop"]
    if b["passed"] < 0:
        return "no_passage", row["stop"]
    if b["flight"] < .08 or not geometry(q)[2][:max(0, b["off"])].any():
        return "flight", b["cross"]
    assert not b["stable"]
    return "landing", min(b["check"], row["stop"]) if b["check"] >= 0 else row["stop"]


def configure(e, key, mode):
    assert mode in CONDITIONS
    obs = e.begin("race", key)
    if mode == "solid":
        return obs, e.bars[1][1]
    q, v = e.data.qpos.copy(), e.data.qvel.copy()
    if mode in GHOST:
        height = e.bars[1][1]
        e.model = projected(e.bars)
    else:
        physical, reading = map(int, mode.split("-"))
        height = reading / 100
        e.bars = (e.bars[0], (13., physical / 100), e.bars[2])
        e.model = track(e.bars)
    e.data, e.view = mj.MjData(e.model), mj.MjData(e.model)
    mj.mj_resetData(e.model, e.data)
    e.data.qpos[:], e.data.qvel[:] = q, v
    mj.mj_forward(e.model, e.data)
    for i, (x, h) in enumerate(e.bars):
        g = e.model.geom(f"gate{i}")
        assert g.pos[0] == x and g.size[2] * 2 == h and e.gates[g.id] == i
    np.testing.assert_array_equal(e.obs(), obs)
    return obs, height


def decision(e, mode, height):
    obs = e.obs()
    if e.next == 1 and obs[22] == 1.:
        if mode == "empty":
            obs[22:] = 0.
        else:
            obs[24] = height * 3.
        return obs, True
    return obs, False


def simulate(path, key, mode):
    e = Lesson(record=True)
    act = actor(path)
    obs, height = configure(e, key, mode)
    cue = -1
    entry = []
    while not e.stop:
        e.advance(act(obs))
        if e.next < len(e.bars) and e.x > e.bars[e.next][0]:
            e.geometry()
            a, ids = e.view, e.ids
            behind = a.geom_xpos[ids, 0] - abs(a.geom_xmat[ids, 2]) * e.halves - e.radii
            if np.min(behind) > e.bars[e.next][0] + .055:
                e.next += 1
        obs, visible = decision(e, mode, height)
        if not e.stop and cue < 0 and visible:
            cue = 4 * e.t
            entry = [e.data.qpos[1], e.data.qpos[2], e.data.qvel[0]]
    if mode in GHOST:
        assert 1 not in e.hits and not any(j == 1 for j, t in e.contacts)
    result, bars = adjudicate(e)
    q = e.trace[:result["stop"] + 1].copy()
    if cue >= len(q) or result["fall"] == cue:
        cue, entry = -1, []
    arrived = first(q[:, 0] >= 15.)
    reached = int(arrived >= 0 and arrived != result["fall"])
    one = bars[0]
    # Exclude downstream information. Check only first-obstacle events already
    # established at this decision, ignoring any hypothetical later re-contact.
    upto = max(0, cue + 1)
    old_hit = 0 <= one["hit"] <= cue
    eligible = int(cue >= 0 and 0 <= one["check"] <= cue and 0 <= one["passed"] <= cue
                   and one["stable"] and one["flight"] >= .08 and not old_hit
                   and geometry(q[:upto])[2][:max(0, one["off"])].any())
    reason, when = first_failure(result, bars, q) if mode not in GHOST else ("", "")
    # A projected/absent obstacle has no official jump or collision ruling.
    prefix = result["prefix"] if mode not in GHOST else -1
    record = dict(key=key, mode=mode, h1=round(e.bars[0][1] * 100),
                  h2=0 if mode in GHOST else round(e.bars[1][1] * 100),
                  reading=0 if mode == "empty" else round(height * 100),
                  cue=cue, legal_at_cue=eligible, arrive=reached, arrival=arrived,
                  fall=result["fall"], stop=result["stop"], metres=result["metres"],
                  prefix=prefix, finish=result["success"] if mode not in GHOST else -1,
                  second_hit=bars[1]["hit"] if mode not in GHOST else -1,
                  second_cross=bars[1]["cross"], first_land=one["land"], first_check=one["check"],
                  failure=reason, diagnostic_tick=when,
                  cue_height=entry[0] if entry else "", cue_tilt=entry[1] if entry else "",
                  cue_speed=entry[2] if entry else "", trace=sha256(q.tobytes()).hexdigest())
    return record, q, result, bars


def paired(job):
    path, arm, seed, key, expected = job
    rows = []
    original, q0, score, bars = simulate(path, key, "solid")
    assert all(score[k] == v for k, v in expected.items()), (score, expected)
    cue = original["cue"]
    last = cue + 1 if cue >= 0 else len(q0)
    for mode in CONDITIONS:
        if mode == "solid":
            row = original
        else:
            row, q, _, _ = simulate(path, key, mode)
            assert row["cue"] == cue and row["legal_at_cue"] == original["legal_at_cue"]
            np.testing.assert_array_equal(q[:last], q0[:last])
            if mode == "projected" and bars[1]["hit"] < 0:
                # With no solver contact the two lanes should match throughout.
                np.testing.assert_array_equal(q, q0)
            if mode == f"{original['h2']}-{original['h2']}":
                assert row["trace"] == original["trace"]
        rows.append(dict(arm=arm, seed=seed, **row))
    return rows


def published():
    with np.load(HOME / "evidence/confirm.npz", allow_pickle=False) as a:
        table = a["exam"]
        final = table[(table["unit"] == 128) & (table["skill"] == list(a["skills"]).index("race"))]
        cols = ("key", "fall", "stop", "success", "prefix", "jumps", "hit", "metres")
        return {(a["arms"][r["arm"]].item(), int(r["seed"]), int(r["key"])):
                {k: r[k].item() for k in cols} for r in final}


def run(root, workers, quick=False):
    root.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    rows = []
    table = published()
    actors = []
    with get_context("fork").Pool(workers) as pool:
        for seed in (SEEDS[:1] if quick else SEEDS):
            with Students(seed=seed) as students:
                jobs = []
                for arm in COHORT:
                    path, proof = students.source(arm, 128)
                    actors.append(proof)
                    for key in (PASSKEYS[:12] if quick else PASSKEYS):
                        jobs.append((path, arm, seed, key, table[arm, seed, key]))
                part = [row for group in pool.imap(paired, jobs, chunksize=2) for row in group]
                assert len(part) == len(jobs) * len(CONDITIONS)
                save(root / f"{seed}.csv", part)
                rows.extend(part)
            print(seed, len(rows), round(monotonic() - start, 1), flush=True)
    data = dict(quick=quick, policies=actors, rows=len(rows), source=sha(Path(__file__)),
                original=sha(HOME / "evidence/confirm.npz"),
                outputs={p.name: sha(p) for p in sorted(root.glob("*.csv"))},
                seconds=round(monotonic() - start, 3))
    (root / "receipt.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    run(args.root, args.workers, args.quick)
