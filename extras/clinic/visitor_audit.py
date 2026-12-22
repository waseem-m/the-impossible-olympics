"""Independent visitor movement loop, matched observation lesions and fresh development starts."""
import argparse
import csv
import json
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from academy.analysis import save
from academy.environment import layout, start_state
from academy.exam import adjudicate
from academy.examine import safety
from academy.projection import digest
from academy.train import sha
from academy.umpire import rebuild
from actors import actor
from extra_meet import CLASSROOM, manifest
from running import Run
from clinic import visitors as v

FRESH = range(424002, 424098)
EXTRA = {
    "Spring": ((12,"none"), (12,"range_preview"), (12,"landing"),
               (12,"range_preview+landing"), (20,"none")),
    "Leap": ((12,"none"), (12,"phase+landing"), (20,"none")),
}
PUBLIC = Path(__file__).parent / "evidence/visitors"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def native(job):
    card, clock, mask, key = job
    r = Run(card["cfg"], seconds=clock)
    r.bars = layout("race", key)
    r.x0 = 0.
    r._load(0.)
    r.world(0)
    r.test_gate = r.next = r.t = 0
    r.train = False
    r.cue = None
    r.hits, r.passed = set(), set()
    r.contacts, r.passages, r.impacts = [], [], {}
    m, d = r.model, r.data
    mj.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = start_state(key)
    mj.mj_forward(m, d)
    q = np.empty((6001,9))
    q[0] = d.qpos
    def capture(env, tick):
        q[tick] = env.data.qpos
    r.tap = capture
    a = actor(CLASSROOM / card["file"])
    h = sha256()
    # Instead of editing an input vector, prevent the original feature code from filling it.
    for label in mask.split("+"):
        if label != "none":
            attr = "preview" if label == "range_preview" else label
            assert getattr(r, attr)
            setattr(r, attr, False)
    stop = 0
    for j in range(1500):
        u = a(r.obs())
        h.update(u.tobytes())
        d.ctrl[:] = u
        r._move()
        r.t += 1
        line = np.flatnonzero(q[4*j+1:4*j+5,0] >= 24.)
        if len(line):
            stop = 4*j+1+int(line[0])
            break
        if not (.8 < d.qpos[1] < 2. and abs(d.qpos[2]) < 1.) or r.t == 1500:
            stop = r.t*4
            break
    # Original specialist contacts index the beginning of a substep, Academy its end.
    e = SimpleNamespace(model=m, data=d, bars=r.bars, skill="race", trace=q, static=False,
                        contacts=[(i,t+1) for i,t in r.contacts if t < stop], feet=r.feet,
                        impacts=r.impacts, gates=r.gates, fid=r.fid, ids=r.ids, halves=r.halves,
                        radii=r.radii, limit=1500, key=key, x0=0., cat=False, stop=stop, jump=False, line=24.)
    row, bars = adjudicate(e)
    real = q[:row["stop"]+1]
    other = rebuild(e, real)
    assert all((b["hit"] >= 0, b["jump"]) == (c["hit"] >= 0, c["jump"])
               for b,c in zip(bars, other, strict=True))
    sweep, mm = safety(e, real, bars) if row["success"] else ("", "")
    return dict(visitor=card["name"], denominator=clock, masked=mask, **row,
                sweep=sweep, mm=mm, trace=digest(real), actions=h.hexdigest())


def work(source, dest, workers, quick):
    visitors = manifest()["runners"]
    names = {visitors[a]["name"]:visitors[a] for a in v.ORDER}
    previous = read(source / "trials.csv")
    if quick:
        previous = [r for r in previous if int(r["key"]) == v.KEYS[0]]
    replay = [(names[r["visitor"]], int(r["denominator"]), r["masked"], int(r["key"])) for r in previous]
    extra = [(names[a], d, b, k) for a, terms in EXTRA.items()
             for k in (FRESH[:1] if quick else FRESH) for d,b in terms]
    dest.mkdir(parents=True, exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        for i, (x, y) in enumerate(zip(previous, pool.imap(native, replay), strict=True),1):
            for name in y:
                lhs = x[name]
                rhs = "" if y[name] is None else str(y[name])
                if name in ("metres", "peak", "apex", "mm") and lhs:
                    assert float(lhs) == float(rhs), (i,name,lhs,rhs)
                else:
                    assert lhs == rhs, (i,name,lhs,rhs)
            if i % 96 == 0:
                print("native replay", i, flush=True)
        fresh = list(pool.imap(native, extra))
    save(dest / "fresh.csv", fresh)
    # No mask-onset time recorded in the independent engine.
    table = v.table([dict(r, changed=-1) for r in fresh])
    for row in table:
        del row["ever_changed"]
    save(dest / "repeat.csv", table)
    doc = dict(quick=quick, source=sha(Path(__file__)), original=sha(source / "trials.csv"),
               matched=len(previous), audit=sha(dest / "fresh.csv"), fresh=len(fresh))
    (dest / "audit.json").write_text(json.dumps(doc, indent=2)+"\n")
    print((dest / "repeat.csv").read_text())


def check(path):
    audit = json.loads((path / "audit.json").read_text())
    first = json.loads((path / "receipt.json").read_text())
    assert not audit["quick"] and not first["quick"]
    assert audit["original"] == sha(path / "trials.csv") == first["data"]
    assert audit["audit"] == sha(path / "fresh.csv")
    assert audit["source"] == sha(Path(__file__)) and first["code"] == sha(Path(v.__file__))
    cards = manifest()["runners"]
    names = {cards[a]["name"]:cards[a] for a in v.ORDER}
    assert first["policies"] == {k:c["sha256"] for k,c in names.items()}
    conditions = {a:[(12, "none"), (20, "none"), *((12,"+".join(b)) for b in v.masks(c["cfg"])[1:])]
                  for a,c in names.items()}
    for f, label, tests, keys in (("trials","summary",conditions,v.KEYS), ("fresh","repeat",EXTRA,FRESH)):
        trials = read(path / (f+".csv"))
        assert len(trials) == (audit["matched"] if f=="trials" else audit["fresh"])
        assert [(r["visitor"],int(r["denominator"]),r["masked"],int(r["key"])) for r in trials] == [
            (a,d,b,k) for a, terms in tests.items() for k in keys for d,b in terms]
        for r in trials:
            assert (r["success"] == "1") == (r["status"] == "pass") == bool(r["sweep"])
            assert len(r["trace"]) == len(r["actions"]) == 64
        table = v.table([dict(changed=-1, **r) for r in trials] if f=="fresh" else trials)
        if f=="fresh":
            for r in table:
                del r["ever_changed"]
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "table.csv"
            save(target, table)
            assert target.read_bytes() == (path / (label+".csv")).read_bytes()
        print(f, len(trials), "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=PUBLIC)
    p.add_argument("--out", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.out:
        work(a.input, a.out, a.workers, a.quick)
    else:
        check(a.input)
