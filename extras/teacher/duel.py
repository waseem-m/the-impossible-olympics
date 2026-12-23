"""Matched races for one lineage with repeated practice. Count fixed opponents only once."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from academy.analysis import save
from teacher import paired,relay as r


def zip_scores(folder,rows):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"attempts.csv"
        save(path,rows)
        with (folder/"attempts.csv.gz").open("xb") as f:
            f.write(gzip.compress(path.read_bytes(),mtime=0))


def unroll(folder):
    with gzip.open(folder/"attempts.csv.gz","rt") as f:
        return list(csv.DictReader(f))


def check(row):
    success = int(row["success"])
    assert success==bool(row["finish"])==bool(row["sweep"])==(row["status"]=="pass")
    assert 0<=int(row["prefix"])<=int(row["jumps"])<=3
    assert 0<int(row["stop"])<=6000 and int(row["steps"])>0
    if success:
        assert int(row["stop"])==int(row["finish"]) and int(row["prefix"])==3
        assert int(row["hit"])==int(row["fall"])==-1
    assert len(bytes.fromhex(row["trace"]))==len(bytes.fromhex(row["actions"]))==32


def times(rows,seeds,keys,fixed,variable):
    """Return [practice, course, common start] times in ticks. One row for a fixed reference."""
    records,setup = {},{}
    assert not set(fixed)&set(variable)
    for row in rows:
        check(row)
        method = row["method"]
        assert method in (*fixed,*variable)
        seed = -1 if row["rep"] in ("",None) else int(row["rep"])
        assert (seed==-1)==(method in fixed)
        t,k = row["skill"],int(row["key"])
        assert t in r.TASKS and k in keys
        assert setup.setdefault((t,k),row["origin"])==row["origin"]
        point = method,seed,t,k
        assert point not in records
        records[point] = r.rank(row)
    assert len(records)==len(keys)*len(r.TASKS)*(len(fixed)+len(variable)*len(seeds))
    return {m:np.array([[[records[m,seed,task,key] for key in keys] for task in r.TASKS]
                        for seed in ((-1,) if m in fixed else seeds)]) for m in (*fixed,*variable)}


def head_to_head(x,y):
    x,y = np.broadcast_arrays(x,y)
    ok,other = x<6001,y<6001
    delta = (x-y)[ok&other]*2
    scores = dict(n=x.size,legal=int(ok.sum()),reference_legal=int(other.sum()),wins=int((x<y).sum()),
                  losses=int((x>y).sum()),ties=int((delta==0).sum()),both_failed=int((~ok&~other).sum()),
                  joint=len(delta),faster=int((delta<0).sum()),slower=int((delta>0).sum()),
                  mean_ms=float(np.mean(delta)) if delta.size else None,
                  median_ms=float(np.median(delta)) if delta.size else None,
                  net=float(np.sign(y-x).mean()),pass_difference=float(ok.mean()-other.mean()))
    assert sum(scores[k] for k in ("wins","losses","ties","both_failed"))==x.size
    return scores


def summary(rows,cube,seeds):
    results,by_seed,contrasts = [],[],[]
    for m,times0 in cube.items():
        roster = [v for v in rows if v["method"]==m]
        assert len(roster)==times0.size
        for j,label in enumerate((*r.TASKS,"pooled")):
            select = slice(j,j+1) if j<2 else slice(None)
            x = times0[:,select]
            runs = [v for v in roster if j==2 or v["skill"]==label]
            assert len(runs)==x.size
            legal = x[x<6001]
            results.append(dict(method=m,course=label,n=x.size,passes=len(legal),rate=len(legal)/x.size,
                                mean_legal_s=np.mean(legal)*.002 if len(legal) else None,
                                prefix=np.mean([int(v["prefix"]) for v in runs]),
                                hits=sum(int(v["hit"])>=0 for v in runs),
                                falls=sum(int(v["fall"])>=0 for v in runs),
                                overlap=sum(v["sweep"]=="overlap" for v in runs)))
            for seed,z in zip(seeds if len(x)>1 else ("",),x,strict=True):
                by_seed.append(dict(method=m,practice=seed,course=label,n=z.size,
                                    passes=int((z<6001).sum()),rate=float((z<6001).mean())))
            for name,control in cube.items():
                if name==m:
                    continue
                contrasts.append(dict(method=m,control=name,course=label,**head_to_head(x,control[:,select])))
    return dict(summary=results,by_seed=by_seed,comparisons=contrasts)


def primary(cube,plan,seed,draws=24000):
    estimates,individual = [],[]
    for name,control,metric in plan:
        x,y = np.broadcast_arrays(cube[name],cube[control])
        assert metric in ("net","legal")
        values = np.sign(y-x) if metric=="net" else ((x<6001).astype(int)-(y<6001).astype(int))
        estimates.append(values.mean(axis=1))
        individual.append(values.mean(axis=(1,2)))
    cis = paired.intervals(estimates,draws,seed,1/120)
    answer = []
    for (name,control,metric),effects,ci in zip(plan,individual,cis,strict=True):
        stats = head_to_head(cube[name],cube[control])
        assert np.isclose(ci["estimate"],stats["net" if metric=="net" else "pass_difference"])
        answer.append(dict(method=name,control=control,metric=metric,**ci,
                           positive=int((effects>0).sum()),negative=int((effects<0).sum()),
                           smallest=np.min(effects),largest=np.max(effects),
                           legal_difference=stats["pass_difference"],
                           threshold=int(ci["lower"]>0 and (metric=="legal" or stats["pass_difference"]>=-.02))))
    return answer
