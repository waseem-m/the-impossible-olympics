"""Recreate practice runs in a standalone copy without changing existing evidence.

With no --train, plan only. Named runs include all earlier training and the
generator dependencies of any practice starts. The supplied frozen base policies
are inputs. Identical floating point behaviour depends on software and CPU.
"""
import argparse
from pathlib import Path
from shutil import copytree,copy2,ignore_patterns
import json
import os
import sys
from practice import ROOT,OUT,batch,save,sha
from ledger import designs,parent,BASE

PRESETS={
    "rise":("approach","beyond/sensor/384",103527,256),
    "rhythm":("approach","timing/margin/128",242814,256),
    "landing":("approach","timing/margin/640",545662,384),
    "step":("passing","timing/margin/640",226294,384),
    "flight":("approach","runup/track/1024",631866,512),
}


def graph():
    jobs=dict(designs())
    starts={}
    def req(name):
        if not name or name in BASE:
            return set()
        job,n=name.rsplit("/",1)
        c=jobs[job]
        assert 0<=int(n)<=c["rounds"]
        assert int(n) in (0,c["rounds"]) or int(n)%c.get("interval",128)==0
        return {job}
    deps={}
    for key,cfg in jobs.items():
        deps[key]=req(parent(cfg))
        for kind in ("starts","landings"):
            if cfg.get(kind):
                name=Path(cfg[kind]).name
                tag="starts/"+name
                purpose,source,seed,n=PRESETS[name]
                assert (kind=="landings")==(purpose=="passing")
                deps[tag]=req(source)
                starts[tag]=(purpose,source,seed,n)
                deps[key].add(tag)
    return jobs,starts,deps


def plan(names):
    jobs,starts,deps=graph()
    todo=set(names or jobs)
    if todo-deps.keys():
        raise ValueError("Unknown job names "+str(sorted(todo-deps.keys())))
    while True:
        before=len(todo)
        todo.update(set().union(*(deps[k] for k in todo)))
        if len(todo)==before:
            break
    while todo:
        available=sorted(k for k in todo if not (deps[k]&todo))
        if not available:
            raise ValueError("Invalid dependency loop")
        yield ([(key,starts[key]) for key in available if key in starts],
               [(key,jobs[key]) for key in available if key in jobs])
        todo.difference_update(available)


def fresh(dest):
    dest=dest.resolve()
    if ROOT in dest.parents and dest.parent!=ROOT/"tmp":
        raise ValueError("Choose a fresh sibling directory, or a child of tmp")
    dest.mkdir(parents=True,exist_ok=False)
    for pattern in ("*.py","*.md","run","play","requirements*.txt"):
        for path in ROOT.glob(pattern):
            copy2(path,dest/path.name)
    for name in ("tools","tests","design","stadium","vendor","core","live"):
        copytree(ROOT/name,dest/name,ignore=ignore_patterns("lock.json","logs","specialists","__pycache__","*.pyc"))
    # Provide the same read-only test inputs as the standalone checkout.
    # They live under tests and cannot be mistaken for new practice outputs.
    if not (dest/"tests/fixtures").is_dir() and (OUT/"examples/gauge-check").is_dir():
        from source_edition import fixtures
        fixtures(dest/"tests/fixtures")
    (dest/"logs").mkdir()
    (dest/"tmp").mkdir()
    save(dest/"REBUILD.json",dict(original=str(ROOT),frozen_base=list(BASE),python=sys.executable))
    print("Fresh source and base weights",dest,flush=True)
    return dest


def execute(names,workers,train):
    if train and not (ROOT/"REBUILD.json").is_file():
        raise ValueError("Use --copy NEW_FOLDER to keep experiments separate")
    if train and (ROOT/"design"/"lock.json").exists():
        raise ValueError("Already sealed. Use another copy for further practice.")
    n=m=0
    for i,(starts,jobs) in enumerate(plan(names)):
        print("Group",i+1,len(starts),"generators",len(jobs),"training jobs",flush=True)
        for key,(kind,source,seed,count) in starts:
            print(" ",key,kind,source,seed,count,flush=True)
            if not train:
                continue
            folder=OUT/key
            if (folder/"manifest.json").exists():
                info=json.loads((folder/"setup.json").read_text())
                assert info["seed"]==seed and info["source"]==source and len(info["keys"])==count
                assert sha(OUT/(source+".pt"))==info["weights"]
                assert sha(folder/"states.npz")==json.loads((folder/"manifest.json").read_text())["sha256"]
                continue
            if kind=="passing":
                from landing_states import generate
            else:
                from approach_states import generate
            generate(source,folder.name,seed,count,workers)
        for key,cfg in jobs:
            print(" ",key,"from",parent(cfg) or "random",flush=True)
            n+=1
            m+=cfg.get("size",2048)*cfg["rounds"]
        if train and jobs:
            batch(jobs,workers)
    print(n,"practice jobs and",m,"sampled decisions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--copy",type=Path,help="create a clean workspace with base policies and isolated test inputs")
    p.add_argument("--train",action="store_true",help="run the selected training plan in the fresh copy")
    p.add_argument("-j",type=int,default=4)
    p.add_argument("names",nargs="*",help="job names, e.g. adapt/low, without the round number")
    a=p.parse_args()
    if a.j<1:
        p.error("Use at least one worker")
    if a.copy:
        destination=fresh(a.copy)
        if a.train:
            os.environ["OLYMPICS_PYTHON"]=sys.executable
            os.execv(str(destination/"run"),["run","tools/rebuild.py","--train","-j",str(a.j),*a.names])
    execute(a.names,a.j,a.train)
