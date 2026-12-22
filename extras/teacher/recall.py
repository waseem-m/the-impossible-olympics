"""Verify replay, task discrimination and deployment of a shared or conditional actor."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.environment import Lesson
from academy.export import KEYS
from academy.train import sha
from teacher import distil as d,examine as g,questions as q

RACE = range(432000,432064)
RECALL = range(432200,432224)
CONTROL = ("graduation","rollback","school","route-stand","route-recover")
CONDITIONS = tuple(f"{k}-{a}" for k in q.STYLE for a in q.ARCH)


def inspect(root,folder,seed,arm,sources,quick):
    guide = {k:d.identity(d.means(path)) for k,path in sources.items()}
    pupils,records,history = {},[],[]
    rounds = 2 if quick else q.ROUNDS
    for k in q.STYLE:
        for m in q.ARCH:
            path = root/f"{arm}-{seed}-{k}-{m}"
            r = json.loads((path/"receipt.json").read_text())
            assert (r["seed"],r["arm"],r["collection"],r["fit"])==(seed,arm,k,m)
            assert sha(Path(q.__file__))==r["code"] and r["rules"]==sha(d.MODULE/"QUERIES.md")
            assert r["guide"]==guide and r["initial"]==guide["rollback"]
            assert sha(path/"mean.npz")==r["file"] and sha(path/"progress.csv")==r["log"]
            assert r["rounds"]==rounds and r["rows"]==q.COUNT*rounds
            assert r["presentations"]==256*r["updates"]==256*rounds*q.BATCHES
            assert r["rate"]==(.0002 if m=="shared" else .001)
            trainable = 64*65*2+6*65
            assert r["trainable"]==(trainable if m=="shared" else 390)
            assert r["stored"]==trainable+(390 if m=="conditional" else 0)
            if m=="conditional":
                assert r["moving"]==guide["rollback"]
            with np.load(path/"mean.npz",allow_pickle=False) as z:
                assert len(z.files)==(8 if m=="conditional" else 6)
                w = [torch.from_numpy(z[f"p{i}"]) for i in range(len(z.files))]
            files = []
            for tensors,digest in ((w[:6],r["moving"]),([*w[:4],*w[-2:]],r["still"])):
                assert d.identity(tensors)==digest
                file = folder/(digest+".pt")
                if not file.exists():
                    torch.save(dict(zip(KEYS,tensors,strict=True)),file)
                assert d.identity(d.means(file))==digest
                files.append(file)
            pupils[f"{k}-{m}"] = files
            records.append(r)
            logs = d.rows(path/"progress.csv")
            assert len(logs)==rounds
            for i,line in enumerate(logs,1):
                assert i==int(line["round"]) and int(line["queries"])==4096
                teacher = (i==1 or k=="paths")
                assert int(line["teacher_moves"])==4096*teacher
                assert line["batches"]==q.checksum([q.sample(seed,i).numpy()])
                if teacher:
                    assert line["labels"]==line["actions"] and int(line["changed"])==0
                history.append(dict(arm=arm,seed=seed,method=f"{k}-{m}",**line))
    for i in range(1,rounds+1):
        selected = [h for h in history if int(h["round"])==i and (h["method"].startswith("paths") or i==1)]
        assert len({(r["inputs"],r["labels"],r["actions"]) for r in selected})==1
    return pupils,records,history


def cases(pupils,early):
    both = {name:[early[name],early[name]] for name in CONTROL[:3]}
    both.update({"route-"+t:[early["rollback"],early[t]] for t in ("stand","recover")})
    both.update(pupils)
    for name,heads in both.items():
        for task in d.TASKS:
            yield name,task,heads
    for t in d.a.TASKS:
        yield "lesson-end",t,[early[t]]*2


def summarize(trials):
    groups = defaultdict(list)
    for r in trials:
        groups[r["arm"],int(r["seed"]),r["method"],r["skill"]].append(r)
    results = []
    for (a,s,m,t),rows in groups.items():
        def total(column):
            return sum(int(r[column]) for r in rows)
        n = len(rows)
        assert len({int(r["key"]) for r in rows})==n
        if t in ("race","run") and ("conditional" in m or "route-" in m):
            same = groups[a,s,"rollback",t]
            assert [(r["key"],r["trace"]) for r in same]==[(r["key"],r["trace"]) for r in rows]
        results.append(dict(arm=a,seed=s,method=m,skill=t,n=n,passes=total("success"),
                            prefix=total("prefix"),hits=sum(int(r["hit"])>=0 for r in rows),
                            falls=sum(int(r["fall"])>=0 for r in rows)))
    return results


def run(root,dest,workers,quick):
    start = monotonic()
    all_records,all_logs = [],[]
    dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sources = q.extract(folder)
        jobs = defaultdict(list)
        commands = Lesson(record=True)
        for (seed,arm),src in sources.items():
            if quick and (seed,arm)!=(3301,"revisit"):
                continue
            new,proof,progress = inspect(root,folder,seed,arm,src,quick)
            all_records.extend(proof)
            all_logs.extend(progress)
            for name,task,paths in cases(new,src):
                keys = RACE if task=="race" else RECALL
                if quick:
                    keys = [432500]
                # The two command bits are fixed at every time in an exam. Check the reset
                # mapping here and independently check every decision on the first reset.
                for key in keys:
                    obs = commands.begin(task,key)
                    stationary = int(q.use_still(obs))
                    assert stationary==int(task in ("stand","recover"))
                    path = paths[stationary]
                    jobs[path,task,key,key==keys[0]].append(dict(seed=seed,arm=arm,method=name,head=stationary))
        print(len(jobs),"distinct exams, including unchanged paths",flush=True)
        answers = []
        with get_context("fork").Pool(workers) as pool:
            for i,(targets,out) in enumerate(zip(jobs.values(),pool.imap(verify,jobs,chunksize=6),strict=True),1):
                for t in targets:
                    answers.append(dict(**t,**out))
                if i%400==0 or i==len(jobs):
                    print(i,round(monotonic()-start,3),flush=True)
    save(dest/"starts.csv",answers)
    table = summarize(answers)
    assert table==summarize(d.rows(dest/"starts.csv"))
    save(dest/"scores.csv",table)
    save(dest/"training.csv",all_logs)
    (dest/"lineages.json").write_text(json.dumps(all_records,indent=2)+"\n")
    costs = dict(quick=quick,seconds=monotonic()-start,source=sha(Path(__file__)),
                 trials=len(answers),distinct=len(jobs),files={f.name:sha(f) for f in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(costs,indent=2)+"\n")
    for m in (*CONTROL,*CONDITIONS):
        print(m,[sum(r["passes"] for r in table if r["skill"]==t and r["method"]==m) for t in d.TASKS])


def verify(job):
    """A second control loop observes the actual input bit at all 8 ms commands on start one."""
    path,task,key,initial = job
    row = g.examine(job)
    if initial:
        from academy.bell import Lane
        weights = d.means(path)
        def respond(obs):
            assert q.use_still(obs)==(task in ("stand","recover"))
            return q.outputs(weights,obs)
        lane = Lane(respond,key)
        if task!="race":
            lane.obs = lane.body.begin(task,key)
            lane.clock = lane.body.limit//125
        while not lane.result:
            lane.act()
        assert q.checksum([lane.poses])==row["trace"]
    return row


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    run(args.root,args.dest,args.workers,args.quick)
