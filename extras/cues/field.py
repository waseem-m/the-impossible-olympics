"""Paired cue and clock effects. Count policies, never treat starts as training seeds."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import gzip
import json

import numpy as np

from academy.analysis import save
from cues import collect as c, testbed as t, single

RAW = t.RECORD/"group"
DEST = t.RECORD/"cohort"
KEYS = tuple(t.KEYS24[:6])
CELLS = set(product(t.SEEDS,t.METHODS))
CONTRASTS = ("cue8_effect","cue12_effect","clock_off","clock_on","interaction")
OUTCOMES = ("reach16","reach24","flat_pass","metres")


def extract(memory,dest):
    """Use only final, previously computed development marks."""
    records = []
    sources = {}
    for study in ("study","races"):
        d = memory/study
        path = d/"exams.csv.gz"
        sources[study] = t.sha(path)
        assert sources[study]==t.load(d/"receipt.json")["inputs" if study=="study" else "files"][path.name]
        with gzip.open(path,"rt") as f:
            for r in csv.DictReader(f):
                if int(r["unit"])!=128 or r["skill"] not in t.ORIGINAL:
                    continue
                records.append({k:r[k] for k in ("seed","arm","key","skill","success","stop","metres")})
    assert len(records)==len(CELLS)*144
    save(dest/"native.csv",records)
    (dest/"sources.json").write_text(json.dumps(sources,indent=2)+"\n")


def groups(src):
    groups = defaultdict(dict)
    block = [r for r in c.inspect(t.RECORD/"case/first")
             if int(r["key"]) in KEYS and r["mode"] in t.BASIC]
    for p in sorted(src.iterdir()):
        if p.is_dir():
            assert t.load(p/"receipt.json")["part"]=="group"
            block.extend(c.inspect(p))
    for r in block:
        index = int(r["seed"]),r["method"]
        cell = int(r["key"]),r["mode"]
        assert cell not in groups[index] and int(r["unit"])==128
        groups[index][cell] = r
    for by in groups.values():
        assert set(by)==set(product(KEYS,t.BASIC))
        assert len({v["weights"] for v in by.values()})==1
    return groups


def marks(native):
    scores = defaultdict(dict)
    for r in native:
        row = scores[int(r["seed"]),r["arm"]]
        k = int(r["key"]),r["skill"]
        assert k not in row
        row[k] = r
    assert set(scores)==CELLS
    for row in scores.values():
        assert set(row)=={(key,m) for m in t.ORIGINAL for key in (t.BLOCK if m=="race" else t.KEYS24)}
    return scores


def contrast(v):
    f,g,x,y = (v[k] for k in t.BASIC)
    return dict(zip(CONTRASTS,(x-f,y-g,g-f,y-x,y-g-x+f),strict=True))


def overview(g,scores):
    assert set(g)==set(scores)==CELLS
    detailed,changes = [],[]
    for seed,m in sorted(CELLS):
        by,row = g[seed,m],scores[seed,m]
        for k in KEYS:
            a,b = by[k,"flat8"],row[k,"run"]
            assert (a["flat_pass"],a["stop"])==(b["success"],b["stop"])
            assert round(float(a["metres"]),5)==float(b["metres"])
        totals = {skill:sum(int(r["success"]) for (k,s),r in row.items() if s==skill) for skill in t.ORIGINAL}
        solid = sum(int(row[k,"race"]["success"]) for k in t.KEYS24)
        disagree = sum(row[k,"race"]["success"]!=row[k,"stride"]["success"] for k in t.KEYS24)
        race = totals["race"]>=48
        phenotype = race and totals["stride"]>=12 and totals["run"]<=6
        info = dict(seed=seed,method=m,**totals,solid24=solid,disagree=disagree,
                    race_half=int(race),profile=int(phenotype))
        for v in OUTCOMES:
            scale = len(KEYS) if v=="metres" else 1
            counts = {tag:sum(float(by[k,tag][v]) for k in KEYS)/scale for tag in t.BASIC}
            changes.append(dict(seed=seed,method=m,metric=v,**counts,**contrast(counts)))
            if v=="reach16":
                info.update({k:int(n) for k,n in counts.items()})
        detailed.append(info)
    return detailed,changes


def report(full,out):
    data,effects = overview(groups(RAW),marks(single.read(full/"native.csv")))
    save(out/"students.csv",data)
    save(out/"effects.csv",effects)
    summary,contrasts = [],[]
    for name,check in (("all",lambda r:True),("other_seeds",lambda r:r["seed"]!=4101),
                       ("competent",lambda r:r["race_half"]),
                       ("competent_other",lambda r:r["race_half"] and r["seed"]!=4101),
                       ("profile",lambda r:r["profile"])):
        for method in ("all",*t.METHODS):
            rows = [r for r in data if check(r) and method in ("all",r["method"])]
            if not rows:
                continue
            ids = {(r["seed"],r["method"]) for r in rows}
            n = len(ids)
            base = dict(subset=name,method=method,n=n,seeds=len({s for s,m in ids}))
            summary.append(dict(**base,half=sum(r["race_half"] for r in rows),
                profile=sum(r["profile"] for r in rows),
                no_flat=sum(r["run"]==0 for r in rows),
                exact=sum(r["run"]==0 and r["stride"]>=20 and r["solid24"]>=20 for r in rows),
                **{k+"_median":np.median([r[k] for r in rows]) for k in (*t.ORIGINAL,"solid24")}))
            for metric in OUTCOMES:
                scale = 1. if metric=="metres" else 100./len(KEYS)
                block = [r for r in effects if r["metric"]==metric and (r["seed"],r["method"]) in ids]
                assert len(block)==n
                for k in CONTRASTS:
                    d = np.asarray([r[k]*scale for r in block])
                    contrasts.append(dict(**base,metric=metric,effect=k,
                        unit="m" if scale==1 else "pp",mean=d.mean(),median=np.median(d),
                        positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum())))
    save(out/"prevalence.csv",summary)
    save(out/"contrasts.csv",contrasts)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--from-memory",type=Path,help="memory/evidence directory on the memory-coach branch")
    opt = p.parse_args()
    if opt.from_memory:
        DEST.mkdir(exist_ok=False)
        extract(opt.from_memory,DEST)
        report(DEST,DEST)
    with TemporaryDirectory() as d:
        report(DEST,Path(d))
        for f in Path(d).iterdir():
            assert f.read_bytes()==(DEST/f.name).read_bytes()
    print("Verified",len(CELLS),"policies ×",len(KEYS),"starts × four cue/clock conditions")
