"""Did the same controller pass balance and legal hurdles? Keep both marginal and joint grades."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

import numpy as np

from academy.analysis import save
from academy.environment import Lesson
from academy.train import sha
from teacher import assembly as a,paired,recall as g,questions as q,relay as r,sprint_score as s

DEST = a.HERE.parent/"dual-exams"
TASKS = ("stand","recover","run","race")
RACE_HEAD = ("route-recover","paths-conditional","questions-conditional")
FOCUS = "questions-conditional"
CONTROL = ("rollback","questions-readout")
COVER = tuple((m,t) for m in a.ARMS for t in TASKS)+(("lesson-end","stand"),("lesson-end","recover"))


def parameters(quick):
    if quick:
        return (3301,),range(438500,438502),2
    return a.GROUP,a.GRADES,q.ROUNDS


def position(seed,method,task):
    if method=="lesson-end":
        return seed,"lesson-"+task
    return seed,method


def plan(dest,tmp,quick):
    seeds,keys,rounds = parameters(quick)
    models = a.students(dest,tmp,seeds,rounds)
    cue = Lesson(record=True)
    heads = {(k,t):int(q.use_still(cue.begin(t,k))) for k in keys for t in TASKS}
    work = defaultdict(list)
    for seed in seeds:
        for m,t in COVER:
            for k in keys:
                still = heads[k,t]
                assert still==int(t in ("stand","recover"))
                net = models[position(seed,m,t)][still]
                if m in RACE_HEAD and not still:
                    assert net==models[seed,"rollback"][0]
                work[net,t,k,k==keys[0]].append(dict(seed=seed,method=m,stationary=still,weights=net.stem))
    return work


def verify_one(job):
    start = process_time()
    verdict = g.verify(job)
    return verdict,process_time()-start


def examine(folder,dest,workers,quick):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        work = plan(folder,tmp,quick)
        scores = []
        cpu,commands,repeat = 0.,0,0
        print(len(work),"unique examiner calls",flush=True)
        with get_context("fork").Pool(workers) as pool:
            for i,((job,owners),(row,elapsed)) in enumerate(
                    zip(work.items(),pool.imap(verify_one,work,chunksize=4),strict=True),1):
                cpu += elapsed
                commands += (row["stop"]+3)//4
                repeat += (row["stop"]+3)//4 if job[-1] else 0
                scores.extend(dict(**owner,**row) for owner in owners)
                if i%400==0 or i==len(work):
                    print(i,len(work),round(monotonic()-start,2),flush=True)
        table = tmp/"scores.csv"
        save(table,scores)
        with (dest/"scores.csv.gz").open("xb") as f:
            f.write(gzip.compress(table.read_bytes(),mtime=0))
    outputs = tables(scores,quick)
    for name,rows in outputs.items():
        save(dest/f"{name}.csv",rows)
    proof = dict(practice=sha(folder/"training.json"),grade=sha(Path(__file__)),batch=quick,
                 rules=sha(a.RULES),native=sha(Path(g.__file__)),bootstrap=sha(Path(paired.__file__)),
                 per_start=len(work),reported=len(scores),commands_through_stop=commands,
                 parallel_check_commands=repeat,cpu=cpu,seconds=monotonic()-start,
                 files={f.name:sha(f) for f in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


def joint(block):
    shape = {v.shape for v in block.values()}
    assert len(shape)==1 and set(block)==set(TASKS)
    return dict(stand_race=block["stand"]&block["race"],
                all_four=np.logical_and.reduce([block[t] for t in TASKS]))


def tables(results,quick):
    seeds,keys,_ = parameters(quick)
    grades = {}
    for row in results:
        k = int(row["key"])
        seed,m,t = int(row["seed"]),row["method"],row["skill"]
        ticket = (seed,m,t,k)
        assert ticket not in grades and (m,t) in COVER and k in keys and seed in seeds
        assert int(row["success"])==(row["status"]=="pass")
        assert int(row["stationary"])==int(t in ("stand","recover"))
        assert bool(row["native"])==(k==keys[0] and t=="race")
        assert bool(row["sweep"])==bool(t=="race" and int(row["success"]))
        grades[ticket] = row
    assert len(grades)==len(COVER)*len(seeds)*len(keys)
    for s in seeds:
        for m in RACE_HEAD:
            for k in keys:
                for t in ("run","race"):
                    old = grades[s,"rollback",t,k]
                    new = grades[s,m,t,k]
                    assert all(new[j]==old[j] for j in ("trace","weights","success","stop"))
    cube = {}
    totals,entries = [],[]
    for m in (*a.ARMS,"lesson-end"):
        skills = ("stand","recover") if m=="lesson-end" else TASKS
        cell = {t:np.array([[int(grades[s,m,t,k]["success"]) for k in keys] for s in seeds],
                           dtype=bool) for t in skills}
        if m!="lesson-end":
            cell.update(joint(cell))
        cube[m] = cell
        for t,v in cell.items():
            totals.append(dict(method=m,measure=t,n=v.size,passes=int(v.sum()),rate=v.mean(),
                               students_with_passes=int(v.any(1).sum()),per_student_min=int(v.sum(1).min()),
                               per_student_max=int(v.sum(1).max())))
            for seed,row in zip(seeds,v,strict=True):
                entries.append(dict(seed=seed,method=m,measure=t,n=len(row),passes=int(row.sum())))
    differences = []
    for m in CONTROL:
        x,y = (cube[name]["stand_race"].astype(int) for name in (FOCUS,m))
        differences.append(x-y)
    estimates = paired.intervals(differences,16000 if not quick else 100,634411,.0125)
    comparisons = [dict(method=FOCUS,control=method,measure="stand_race",**score,
                        gained=int((delta>0).sum()),lost=int((delta<0).sum()))
                   for method,score,delta in zip(CONTROL,estimates,differences,strict=True)]
    return dict(summary=totals,students=entries,comparisons=comparisons)


def audit(folder,dest,quick=False):
    proof = r.read(dest/"receipt.json")
    assert proof["practice"]==sha(folder/"training.json") and proof["batch"]==quick
    assert proof["grade"]==sha(Path(__file__)) and proof["rules"]==sha(a.RULES)
    assert proof["native"]==sha(Path(g.__file__)) and proof["bootstrap"]==sha(Path(paired.__file__))
    for k,digest in proof["files"].items():
        assert sha(dest/k)==digest
    with gzip.open(dest/"scores.csv.gz","rt") as f:
        results = list(csv.DictReader(f))
    with TemporaryDirectory() as temp:
        work = plan(folder,Path(temp),quick)
        assert len(work)==proof["per_start"] and len(results)==proof["reported"]
        offset,commands,repeated = 0,0,0
        for (file,t,k,initial),owners in work.items():
            first = results[offset]
            for owner in owners:
                row = results[offset]
                assert (row["skill"],int(row["key"]),row["weights"])==(t,k,file.stem)
                assert all(row[field]==str(v) for field,v in owner.items())
                assert row["trace"]==first["trace"]
                offset += 1
            commands += (int(first["stop"])+3)//4
            repeated += (int(first["stop"])+3)//4 if initial else 0
        assert offset==len(results) and commands==proof["commands_through_stop"]
        assert repeated==proof["parallel_check_commands"]
    outputs = tables(results,quick)
    for name,records in outputs.items():
        s.same(dest/f"{name}.csv",records)
    for m in (*a.ARMS,"lesson-end"):
        print(m,[v["passes"] for v in outputs["summary"] if v["method"]==m])
    print(outputs["comparisons"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("action",choices=("grade","audit"))
    p.add_argument("--source",type=Path,default=a.HERE)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    opt = p.parse_args()
    if opt.action=="grade":
        examine(opt.source,opt.out,opt.workers,opt.quick)
    audit(opt.source,opt.out,opt.quick)
