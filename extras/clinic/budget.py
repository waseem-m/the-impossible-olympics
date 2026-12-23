"""Historical checkpoint comparison on matched visitor courses, with no feedback to PPO."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from academy.analysis import Review, save
from academy.environment import HOME
from academy.examine import ARMS, CURVE, SEEDS, PROBE
from academy.export import params, fingerprint
from academy.train import SLOT, sha
from clinic import lineage
from clinic.benchmark import STARTS
from clinic.score import evaluate
from clinic.visitors import integrate, manifest

# Closest unmodified checkpoints first, then proceed in chronological order.
NEAR = (896, 1024)
TRACE = tuple(i for i in lineage.CHECKS if i not in (*NEAR, 1280))


@lru_cache(None)
def earlier():
    reader = Review(HOME / "evidence/confirm.npz")
    assert tuple(CURVE) == tuple(range(0,129,8))
    picks = {}
    for a in ARMS:
        choices = {}
        for s in SEEDS:
            for u in CURVE:
                b = reader.blocks[s,a,u,"race"][:24]
                assert np.array_equal(b["key"], PROBE)
                choices[u,s] = int(b["success"].sum())
        u, s = min(choices, key=lambda key:(-choices[key], *key))
        picks[a] = dict(arm=a, seed=s, unit=u, decisions=u*3*SLOT, passes=choices[u,s])
    return picks


def evidence(a, s, u):
    card = Review(HOME / "evidence/confirm.npz")
    return card.blocks[s,a,u,"race"][:24]


def old_job(job):
    a,s,u,path,k = job
    return evaluate((a,s,"earlier",3*u,path,k))


def visitor_job(job):
    check, path, key = job
    row,_ = integrate(dict(walk(), file=str(path)), key)
    return dict(check=check, decisions=lineage.PRIOR + check*lineage.DELTA, **row)


@lru_cache(None)
def walk():
    return manifest()["runners"]["walkRace"]


def aggregate(batch):
    successes = [int(r["stop"])*.002 for r in batch if int(r["success"])]
    assert tuple(int(r["key"]) for r in batch) == STARTS
    return dict(visitor48=sum(int(r["success"]) for r in batch[:48]),
                fresh96=sum(int(r["success"]) for r in batch[48:]), all144=len(successes),
                one=sum(int(r["prefix"])>=1 for r in batch), two=sum(int(r["prefix"])>=2 for r in batch),
                contact=sum(int(r["hit"])>=0 for r in batch), fell=sum(int(r["fall"])>=0 for r in batch),
                legal_s=np.mean(successes) if successes else None,
                speed=np.mean(24./np.array(successes)) if successes else None,
                sensitive=sum(r["sweep"]=="overlap" for r in batch))


def run_earlier(root, dest, workers):
    out = []
    picks = earlier()
    with get_context("fork").Pool(workers) as pool:
        for a, row in picks.items():
            s,u = row["seed"],row["unit"]
            path = root / f"{a}-{s}/{3*u}.pt"
            config = json.loads((path.parent / "setup.json").read_text())
            assert config["settings"]["seed"] == s and config["options"]["version"] == 2
            source = evidence(a,s,u)
            jobs = [(a,s,u,path,k) for k in (*PROBE,*STARTS)]
            results = list(pool.imap(old_job,jobs,chunksize=4))
            for r, y in zip(results[:24],source,strict=True):
                for k in ("key","success","stop","hit","fall","prefix","jumps"):
                    assert r[k] == y[k]
            save(dest / f"{a}.csv", results)
            out.append(dict(**row, sha=sha(path), mean=fingerprint(params(path, "net").values()),
                            **aggregate(results[24:])))
            print(a,s,u,row["passes"],"on new starts",out[-1]["all144"],flush=True)
    save(dest / "summary.csv",out)


def run_spring(archive, dest, stages, workers):
    totals = []
    with get_context("fork").Pool(workers) as pool:
        for i in stages:
            path = (archive / f"{i}.pt").resolve()
            result = list(pool.imap(visitor_job, [(i,path,k) for k in STARTS], chunksize=3))
            save(dest / f"{i}.csv",result)
            totals.append(dict(check=i, decisions=result[0]["decisions"], sha=sha(path),
                               **aggregate(result)))
            print("Spring", i, totals[-1]["decisions"], totals[-1]["visitor48"],
                  totals[-1]["fresh96"], flush=True)
    save(dest / "summary.csv",totals)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("near","exact","earlier","history","picks"))
    p.add_argument("--source", type=Path, help="Old extras folder for Spring or Academy confirm directory")
    p.add_argument("--out", type=Path)
    p.add_argument("--repeat", type=Path, help="Reconstructed chain for exact match")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.mode=="picks":
        print(json.dumps(earlier(), indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        if args.mode=="earlier":
            run_earlier(args.source,args.out,args.workers)
        else:
            old, _ = lineage.provenance(args.source)
            if args.mode=="exact":
                new = args.repeat / "cadence/long"
                lineage.compare(old, new)
                run_spring(new,args.out,[lineage.RID],args.workers)
            else:
                run_spring(old,args.out,NEAR if args.mode=="near" else TRACE,args.workers)
