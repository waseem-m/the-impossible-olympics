"""Apply unchanged visitor observation maps and policies to Academy physics and rulings."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from academy.analysis import save
from academy.environment import Lesson
from academy.exam import adjudicate
from academy.examine import safety
from academy.projection import digest
from academy.train import sha
from actors import actor
from extra_meet import manifest, CLASSROOM
from running import Run

ORDER = ("walkBase", "walkSecond", "walkRace")
KEYS = range(422004, 422052)


def masks(cfg):
    features = [k for k in ("range_preview", "phase", "landing") if cfg.get(k)]
    return [terms for i in range(len(features)+1) for terms in combinations(features, i)]


def sensor(e, cfg, clock):
    # Use the simulator's own native state and an auxiliary geometry workspace.
    r = Run(cfg, seconds=clock)
    for k in ("model", "data", "view", "bars", "feet", "fid", "ids", "radii", "halves"):
        setattr(r, k, getattr(e, k))
    r.x0 = 0.
    r.cue = None
    r.train = False
    r.test_gate = r.next = r.t = r.w = 0
    r.passed, r.passages = set(), []
    assert cfg.get("hold", 1) == 1 and r.skip == 4
    return r


def blind(r, full, mask):
    x = full.copy()
    if "phase" in mask:
        assert r.phase
        x[r.phase_start:r.phase_start+170] = 0
    if "landing" in mask:
        assert r.landing
        x[r.core_width-22:r.core_width] = 0
    if r.reference is not None:
        n = r.reference_width
        for offset, length, label in [(r.phase_start, 170, "phase"), (r.core_width-22, 22, "landing")]:
            if label in mask:
                x[n+offset:n+offset+length] = 0
    if "range_preview" in mask:
        assert r.preview
        x[r.before_width:r.interval_start] = 0
    return x


def move(e, r, action):
    # Academy actions and stop. Visitor rear-edge detection at the native 2 ms cadence.
    begin = e.t*4
    e.advance(action)
    r.t = e.t
    if r.next < len(r.bars):
        for t in range(begin+1, (e.stop or e.t*4)+1):
            if e.trace[t, 0] <= r.bars[r.next][0]:
                continue
            r.view.qpos[:] = e.trace[t]
            mj.mj_fwdPosition(r.model, r.view)
            count = r.next
            r._score(r.view, t)
            if r.next != count:
                break


def integrate(card, key, clock=12, mask=(), baseline=None, audit=True):
    e = Lesson(record=True)
    e.begin("race", key)
    r = sensor(e, card["cfg"], clock)
    act = actor(CLASSROOM / card["file"])
    changed = -1
    seen = []
    commands = sha256()
    while not e.stop:
        full = r.obs()
        obs = blind(r, full, mask) if mask else full
        if baseline is not None and changed == -1:
            q0, ref = baseline
            assert np.array_equal(e.data.qpos, q0[e.t*4])
            assert np.array_equal(full, ref[e.t])
            if not np.array_equal(obs, full):
                changed = e.t*4
        if not mask:
            seen.append(full)
        action = act(obs)
        commands.update(action.tobytes())
        move(e, r, action)
    row, bars = adjudicate(e)
    q = e.trace[:row["stop"]+1].copy()
    if baseline is not None:
        if changed == -1:
            np.testing.assert_array_equal(q, baseline[0][:len(q)])
        else:
            np.testing.assert_array_equal(q[:changed+1], baseline[0][:changed+1])
    check, mm = safety(e, q, bars) if audit and row["success"] else ("", "")
    result = dict(visitor=card["name"], denominator=clock, masked="+".join(mask) or "none",
                  width=r.observation_space.shape[0], changed=changed, **row,
                  sweep=check, mm=mm, trace=digest(q), actions=commands.hexdigest())
    # Keep substeps through the final action during validation of sensor prefixes.
    return result, (e.trace[:e.stop+1].copy(), seen)


def trial(job):
    card, k = job
    ref, tape = integrate(card, k)
    rows = [ref, integrate(card, k, 20)[0]]
    for terms in masks(card["cfg"])[1:]:
        rows.append(integrate(card, k, 12, terms, tape)[0])
    return rows


def table(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["visitor"], int(r["denominator"]), r["masked"]].append(r)
    result = []
    for (visitor, clock, mask), group in groups.items():
        ref = groups[visitor, 12, "none"]
        assert [x["key"] for x in group] == [x["key"] for x in ref]
        y = np.array([int(x["success"]) for x in group])
        old = np.array([int(x["success"]) for x in ref])
        pref = np.array([int(x["prefix"]) for x in group])
        result.append(dict(visitor=visitor, denominator=clock, masked=mask, starts=len(group),
                           legal=y.sum(), one=(pref>=1).sum(), two=(pref>=2).sum(),
                           all_three=(pref==3).sum(), fell=sum(int(x["fall"])>=0 for x in group),
                           contact=sum(int(x["hit"])>=0 for x in group),
                           later_loss=(y<old).sum(), later_gain=(y>old).sum(),
                           ever_changed=sum(int(x["changed"])>=0 for x in group),
                           sensitive=sum(x["sweep"] == "overlap" for x in group)))
    return result


def run(dest, workers, quick):
    cards = manifest()["runners"]
    keys = KEYS[:2] if quick else KEYS
    jobs = [(cards[name], k) for name in ORDER for k in keys]
    dest.mkdir(parents=True, exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        data = [r for group in pool.imap(trial, jobs) for r in group]
    save(dest / "trials.csv", data)
    result = table(data)
    save(dest / "summary.csv", result)
    receipt = dict(code=sha(Path(__file__)), quick=quick, rows=len(data),
                   policies={cards[a]["name"]: cards[a]["sha256"] for a in ORDER},
                   data=sha(dest / "trials.csv"))
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print((dest / "summary.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    run(a.dest, a.workers, a.quick)
