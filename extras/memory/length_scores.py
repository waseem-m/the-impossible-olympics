"""Diagnostic comparisons of longer lessons, longer racing and longer careers.

Ages are integers through 256. This module deliberately does not put them in
the historical Academy's uint8 age field. All uncertainty uses training seeds.
"""
from argparse import ArgumentParser
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from academy.analysis import estimate, save
from academy.environment import EXAMS, STILL, profile, pulse
from academy.tables import SAFETY, STATUS
from academy.train import SLOT, sha
from memory import long_exams as exam, longer, extension, races, records
from memory.longer import (ALL, COMMON, MAJOR, EXAM, PROBE, preparation,
                           plan, lessons, tests, WIDTH, UNITS)
from memory.long_exams import PUBLIC, REGULAR, DOUBLE, STOCK, read

UNIT = 3*SLOT
FEATURES = ("success", "prefix", "hit", "fall")


def validate(row, expected):
    s,a,u,t,k = expected
    assert (int(row["seed"]),row["arm"],int(row["unit"]),row["skill"],int(row["key"])) == expected
    ok = int(row["success"])
    status = row["status"]
    assert status in STATUS and ok == (status == "pass")
    stop,hit,fall = (int(row[m]) for m in ("stop","hit","fall"))
    assert 0 < stop <= 4*profile(t)[0] and -1 <= hit <= stop and fall in (-1,stop)
    assert not ok or hit == fall == -1
    assert int(row["exposed"]) == (t=="recover" and stop>pulse(k)[0]*4)
    assert bool(row["sweep"]) == (t=="race" and ok) and row["sweep"] in SAFETY
    assert not row["audit"]
    assert np.isfinite(float(row["metres"]))
    if t in STILL:
        quiet = all(row[f]=="1" for f in ("zone","slow","steady"))
        assert quiet == int(row["rest"])
        assert ok == (quiet and (t!="up" or int(row["jumps"])==1))
        assert (fall < 0) == bool(row["zone"])
    elif t=="run":
        x = float(row["metres"])
        assert abs(x-16.) <= 1e-5 or ok == (x>=16. and fall<0)
    else:
        assert 0 <= int(row["prefix"]) <= int(row["jumps"]) <= 3
        assert ok == bool(row["finish"])
        assert not ok or (int(row["finish"]) == stop and int(row["prefix"]) == 3)
    return row


def summary(trials):
    n = len(trials)
    length = [int(r["stop"])*.002 for r in trials if r["status"]=="pass" and r["finish"]]
    passes = sum(int(r["success"]) for r in trials)
    return dict(n=n,passes=passes,success=passes/n,
                prefix=np.mean([int(r["prefix"]) for r in trials]),
                hit=np.mean([int(r["hit"])>=0 for r in trials]),
                fall=np.mean([int(r["fall"])>=0 for r in trials]),
                legal_s=np.mean(length) if length else None,
                speed_mps=np.mean(24./np.asarray(length)) if length else None,
                **{f"sweep_{f}":sum(r["sweep"]==f for r in trials) for f in SAFETY[1:]})


def read_evidence(folder):
    doc = read(folder/"receipt.json")
    seeds = exam.seeds()
    assert tuple(doc["seeds"]) == seeds
    assert sha(Path(longer.__file__)) == doc["code"] and doc["allocation"] == sha(exam.CLOCK)
    assert set(doc["files"]) == {"exams.csv.gz","practice.csv.gz","audits.json","parity.json"}
    for name, digest in doc["files"].items():
        assert sha(folder/name) == digest
    check = read(folder/"parity.json")
    assert check["extended"]["marks"]["25"] == check["stock"]["marks"]["25"]
    assert check["extended-coach"]["marks"]["25"] != check["stock"]["marks"]["25"]
    bills, practice, cells = [], {}, {}
    batch = read(folder/"audits.json")
    with gzip.open(folder/"practice.csv.gz","rt") as f:
        stream = csv.DictReader(f)
        for s,block in zip(seeds,batch,strict=True):
            assert s == block["seed"]
            exam.check_block(block["arms"])
            for a in ALL:
                order = plan(a)
                b = block["arms"][a]
                assert set(map(int,b["marks"])) == longer.saves(a)
                assert all(n==order.count(t)*SLOT for t,n in b["counts"].items())
                assert b["reads"] == (WIDTH-12)*longer.UPDATES*longer.STEPS*longer.REMIND
                bills.append(dict(seed=s,arm=a,**{k:b[k] for k in
                                  ("steps","optimizer","reads","cpu","seconds","teacher_seconds")},
                                  prep_steps=preparation(a)*UNIT,race_steps=b["counts"]["race"]))
                for u in range(1,UNITS+1):
                    r = next(stream)
                    assert (int(r["seed"]),r["arm"],int(r["unit"])) == (s,a,u)
                    assert r["lesson"] == order[3*u-1]
                    assert abs(float(r["lr"])-longer.rate(1-u/UNITS))<=5.1e-9
                    assert float(r["std"]) > 0. and 0.<=float(r["saturation"])<=1.
                    practice[s,a,u] = {k:float(r[k]) for k in ("std","saturation","lr")}
        assert next(stream,None) is None
    with gzip.open(folder/"exams.csv.gz","rt") as f:
        stream = csv.DictReader(f)
        for s in seeds:
            for a in ALL:
                for (slot,t),keys in sorted(tests(a).items()):
                    tag = (s,a,slot//3,t)
                    assert tag not in cells and 3*tag[2] == slot
                    cells[tag] = [validate(next(stream),(*tag,k)) for k in keys]
        assert next(stream,None) is None
    return seeds,bills,practice,cells


def progress(y,p):
    """Use only the fixed 16-unit grid; confirmation dates the second check."""
    y,p = map(lambda x:np.asarray(x,dtype=float),(y,p))
    assert y.shape == p.shape == (len(COMMON),)
    assert np.all((y>=0.)&(y<=1.)) and np.all((p>=0.)&(p<=3.))
    early = np.flatnonzero(y>0.)
    steady = np.flatnonzero((y[1:]>=.25)&(y[:-1]>=.25))+1
    return dict(first=COMMON[early[0]]*UNIT if len(early) else None,
                sustained=COMMON[steady[0]]*UNIT if len(steady) else None,
                success_area=np.trapezoid(y,x=COMMON)/UNITS,
                prefix_area=np.trapezoid(p,x=COMMON)/UNITS)


def paired(seq,series):
    """One paired difference for each training seed, never one per reset."""
    results = []
    for name,metric,a,u,b,v,x,y in series:
        assert list(x)==list(y)==list(seq)
        delta = [x[s]-y[s] for s in seq]
        results.append(dict(question=name,metric=metric,arm=a,unit=u,reference=b,ref_unit=v,
                            seeds=len(seq),**estimate(delta)))
    return results


def compute(seq,bills,practice,cells):
    rows,curves,learning,efficiency,major,equal,contrasts = [],[],[],[],[],[],[]
    marks = {}
    for (s,a,u,t),group in cells.items():
        if u:
            detail = practice[s,a,u]
        else:
            detail = dict(std=.5,saturation=None,lr=None)
        tag = dict(seed=s,arm=a,unit=u,skill=t,steps=u*UNIT,
                   race_steps=max(0,u-preparation(a))*UNIT,**detail)
        r = dict(**tag,**summary(group))
        marks[s,a,u,t] = r
        rows.append(r)
        if t=="race":
            if u in COMMON:
                assert [int(row["key"]) for row in group[:len(PROBE)]]==list(PROBE)
                curves.append(dict(**tag,**summary(group[:len(PROBE)])))
            if u in MAJOR:
                assert [int(row["key"]) for row in group]==list(EXAM)
                major.append(r)
                exposure = u-preparation(a)
                if exposure in (64,128):
                    equal.append(dict(full_units=exposure,**r))
    assert len(equal)==2*len(seq)*len(ALL)
    for s in seq:
        for a in ALL:
            part = [r for r in curves if (r["seed"],r["arm"])==(s,a)]
            assert [r["unit"] for r in part]==list(COMMON)
            efficiency.append(dict(seed=s,arm=a,**progress(*([r[m] for r in part] for m in ("success","prefix")))))
            for t,mid,end in lessons(a):
                half,full,final = [marks[s,a,u,t] for u in (mid,end,UNITS)]
                assert half["n"]==full["n"]==final["n"]==24
                learning.append(dict(seed=s,arm=a,skill=t,mid=mid,end=end,
                                     halfway=half["passes"],complete=full["passes"],final=final["passes"],
                                     second_half=full["success"]-half["success"],
                                     change=final["success"]-full["success"],
                                     mastery=int(full["passes"]>=18),
                                     retained=int(full["passes"]>=18 and final["passes"]>=18),
                                     severe=int(full["passes"]>=18 and final["passes"]<=6)))
    def compare(name,a,u,b,v,t="race",metrics=FEATURES):
        for m in metrics:
            x = {s:marks[s,a,u,t][m] for s in seq}
            y = {s:marks[s,b,v,t][m] for s in seq}
            assert all(marks[s,a,u,t]["n"]==marks[s,b,v,t]["n"] for s in seq)
            contrasts.append((name,m,a,u,b,v,x,y))
    for a in ALL:
        for t,mid,end in lessons(a):
            compare("second_half_"+t,a,end,a,mid,t,("success",))
            compare("retained_"+t,a,UNITS,a,end,t,("success",))
            if a in DOUBLE:
                b = REGULAR[DOUBLE.index(a)]
                compare("longer_"+t,a,end,b,end//2,t,("success",))
                compare("entry_"+t,a,mid,b,end//2,t,("success",))
        for u in (192,256):
            for b in ("direct","progressive"):
                if a!=b:
                    compare("same_age",a,u,b,u)
        if a!="direct":
            for e in (64,128):
                compare("same_racing",a,e+preparation(a),"direct",e)
        compare("later",a,256,a,128)
    for u in (192,256):
        for a,b in zip(DOUBLE,REGULAR,strict=True):
            compare("allocation",a,u,b,u)
        for plain,coach in (REGULAR,DOUBLE):
            compare("coach",coach,u,plain,u)
    means = []
    for a in ALL:
        for u in COMMON:
            subset = [r for r in curves if r["unit"]==u and r["arm"]==a]
            assert [r["seed"] for r in subset]==list(seq)
            for k in FEATURES:
                means.append(dict(arm=a,unit=u,metric=k,**estimate([r[k] for r in subset])))
    return dict(ledger=bills,cells=rows,major=major,exposure=equal,curves=curves,average=means,
                learning=learning,efficiency=efficiency,contrasts=paired(seq,contrasts))


def cross_budget(seq,cells,short,folder,original,length=PUBLIC):
    """Pair by initialization. Progressive changes its schedule earlier than the other arms."""
    old_marks = {(r["seed"],r["arm"]):r["marks"] for r in read(folder/"marks.json")}
    with (original/"ledger.csv").open() as f:
        main = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    long_marks = {(b["seed"],a):x["marks"] for b in read(length/"audits.json") for a,x in b["arms"].items()}
    for s in seq:
        for a in STOCK:
            u = exam.unchanged_slots(a,s)
            old = old_marks[s,a][str(u)] if a in ("direct","progressive") else main[s,a]["at_"+str(u)]
            assert old == long_marks[s,a][str(u)]
    summaries = {(s,a,t):summary(cells[s,a,256,t]) for s in seq for a in ALL for t in (*EXAMS,"tour")}
    deltas,rows = [],[]
    for a in ALL:
        ref = REGULAR[DOUBLE.index(a)] if a in DOUBLE else a
        for t in (*EXAMS,"tour"):
            for k in (FEATURES if t in ("race","tour") else ("success",)):
                x,y = {},{}
                for s in seq:
                    r = short[s,ref,128,t]
                    assert list(r["key"])==[int(i["key"]) for i in cells[s,a,256,t]]
                    x[s] = summaries[s,a,t][k]
                    y[s] = (r[k]>=0).mean() if k in ("hit","fall") else r[k].mean()
                    rows.append(dict(seed=s,arm=a,reference=ref,task=t,metric=k,
                                     longer=x[s],shorter=y[s],difference=x[s]-y[s]))
                deltas.append(("double_budget_"+t,k,a,256,ref,128,x,y))
    return dict(budgets=rows,doubled=paired(seq,deltas))


def run(dest=None,short=False):
    seq,bills,practice,cells = read_evidence(PUBLIC)
    tables = compute(seq,bills,practice,cells)
    if short:
        races.check(extension.OUTPUT,records.BASE)
        cohort,_ = races.expand(extension.OUTPUT,records.BASE)
        tables = cross_budget(seq,cells,cohort,extension.OUTPUT,records.BASE)
    target = dest or PUBLIC/("matched" if short else "summary")
    if dest:
        dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as td:
        for name,rows in tables.items():
            path = Path(td)/(name+".csv")
            save(path,rows)
            if dest:
                (target/path.name).write_bytes(path.read_bytes())
            assert path.read_bytes()==(target/path.name).read_bytes(), name
    print(len(bills),"careers",sum(r["steps"] for r in bills),"decisions",
          sum(map(len,cells.values())),"trials",len(tables),"tables")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--write",type=Path)
    p.add_argument("--short",action="store_true")
    a = p.parse_args()
    run(a.write,a.short)
