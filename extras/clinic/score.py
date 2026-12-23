"""Grade all checkpoints with the original 2 ms referee, including illegal starts."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from academy.analysis import save
from academy.exam import trial, first
from academy.examine import safety
from academy.projection import Students, digest
from academy.train import SLOT, BATCH, sha
from clinic import train
from clinic.train import PILOT, PARENTS, name

SCREEN = range(421002, 421026)


def jobs(root, source, parent, arms, marks, keys, offset):
    checks, work = [], []
    with Students(seed=parent) as bank:
        orig, proof = bank.source(source, 128)
        r, _, e = trial(orig, "race", keys[0])
        q = e.trace[:r["stop"]+1].copy()
    for a, spec in arms.items():
        folder = root / name(source, parent, a)
        info = json.loads((folder / "setup.json").read_text())
        done = json.loads((folder / "complete.json").read_text())
        assert sha(folder / "setup.json") == done["setup"]
        assert sha(folder / "progress.csv") == done["progress"]
        assert info["arm"] == a and info["parent"] == parent and info["proof"] == proof
        assert info["recipe"] == asdict(spec) and info["marks"] == list(marks)
        assert info["code"] == sha(Path(train.__file__))
        assert info["xml"] == sha(train.WALK_XML)
        for file, stamp in info["originals"].items():
            assert stamp == sha(train.HOME / file)
        assert info["settings"]["seed"] == offset + parent
        assert done["decisions"] == SLOT * marks[-1] == BATCH * done["updates"]
        checks.append(dict(**info, **done))
        for m in marks:
            path = folder / f"{m}.pt"
            assert sha(path) == done["weights"][str(m)]
            if m == 0:
                initial, _, e = trial(path, "race", keys[0])
                assert r == initial
                np.testing.assert_array_equal(q, e.trace[:initial["stop"]+1])
                if a != next(iter(arms)):
                    continue
            work.extend((source, parent, "frozen" if m == 0 else a, m, path, k) for k in keys)
    assert len({r["critic"] for r in checks}) == len({r["stream"] for r in checks}) == 1
    for noise in {r["recipe"]["noise"] for r in checks}:
        assert len({r["weights"]["0"] for r in checks if r["recipe"]["noise"] == noise}) == 1
    return checks, work


def evaluate(job):
    source, parent, arm, slot, path, key = job
    row, bars, env = trial(path, "race", key)
    q = env.trace[:row["stop"]+1]
    assert np.isfinite(q).all()
    assert row["success"] == int(q[-1,0] >= 24 and row["fall"] < 0 and all(b["jump"] for b in bars))
    check, mm = safety(env, q, bars) if row["success"] else ("", "")
    def reached(x):
        t = first(q[:,0] >= x)
        return int(t >= 0 and t != row["fall"])
    return dict(source=source, parent=parent, arm=arm, slot=slot, **row, hit_bar1=bars[0]["hit"],
                hit_bar2=bars[1]["hit"], hit_bar3=bars[2]["hit"],
                to9=reached(9.), to15=reached(15.), to24=reached(24.),
                sweep=check, mm=mm, trace=digest(q))


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source"], int(r["parent"]), r["arm"], int(r["slot"]))].append(r)
    out = []
    for (s, p, a, m), records in groups.items():
        assert len(set(int(r["key"]) for r in records)) == len(records)
        def array(k):
            return np.asarray([float(r[k]) for r in records])
        legal = array("success") == 1
        out.append(dict(source=s, parent=p, arm=a, slot=m, n=len(records), passes=int(legal.sum()),
                        one=int((array("prefix")>=1).sum()), two=int((array("prefix")>=2).sum()),
                        three=int((array("prefix")>=3).sum()), prefix=array("prefix").mean(),
                        falls=int((array("fall")>=0).sum()), contacts=int((array("hit")>=0).sum()),
                        arrived=int(array("to24").sum()), reached15=int(array("to15").sum()),
                        metres=array("metres").mean(),
                        seconds=array("stop")[legal].mean()*.002 if legal.any() else "",
                        sensitivity=sum(r["sweep"] == "overlap" for r in records)))
    return out


def grade(root, dest, sources, parents, arms, marks, keys, offset, workers):
    dest.mkdir(parents=True, exist_ok=False)
    scores, receipts = [], []
    with get_context("fork").Pool(workers) as pool:
        for source in sources:
            for p in parents:
                records, work = jobs(root, source, p, arms, marks, keys, offset)
                receipts.extend(records)
                batch = list(pool.imap(evaluate, work, chunksize=4))
                assert len(batch) == len(keys)*(1 + (len(marks)-1) * len(arms))
                scores.extend(batch)
                save(dest / f"{source}-{p}.csv", batch)
                for r in summary(batch):
                    print(source, p, r["arm"], r["slot"], "legal", r["passes"], "/",
                          r["n"], "one", r["one"], "two", r["two"], "fell", r["falls"], flush=True)
    save(dest / "summary.csv", summary(scores))
    (dest / "receipts.json").write_text(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    grade(a.root, a.root / "grades", ["academy"], PARENTS, PILOT, (0,16,32), SCREEN, 620000, a.workers)
