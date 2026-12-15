"""Build transparent validation shortlists from the small per-update screens."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from practice import OUT,ROOT,save
from running import EVENTS


def rounds(folder):
    data=defaultdict(list)
    with (folder/"screen.csv").open() as f:
        for r in csv.DictReader(f):
            data[int(r["round"])].append(r)
    return data


def choose(task,series,n=2,include=(),world=None,end=False):
    """Use clean passes only to screen quickly. Never replace verified jumps."""
    paths=[]
    if world and task!="physics":
        raise ValueError("World is only for human runners")
    for key in series:
        for p in sorted(OUT.glob(key)):
            if not p.is_dir() or not (p/"config.json").exists():
                continue
            cfg=json.loads((p/"config.json").read_text())["cfg"]
            if cfg["task"]!=task:
                continue
            parts=rounds(p)
            ranking=[]
            for k,rows in parts.items():
                if world:
                    rows=[r for r in rows if r["event"]==world]
                def avg(s):
                    return mean(float(r[s]) for r in rows)
                if task=="physics":
                    score=(avg("finish"),avg("seconds"),avg("metres"))
                else:
                    score=(avg("clean"),avg("finish"),avg("metres"),avg("seconds"))
                ranking.append((score,-k))
            ids=[-k for _,k in sorted(ranking,reverse=True)[:n]]
            if end:
                assert (p/"done.json").exists()
                ids.append(cfg["rounds"])
            paths.extend(str(p.relative_to(OUT)/str(k)) for k in ids)
    paths.extend(include)
    for name in dict.fromkeys(paths):
        record=[name,task,name]
        if world:
            record.append([world])
        yield record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("task",choices=["walk","cat","physics"])
    p.add_argument("series",nargs="+",help="Unexpanded paths under results, e.g. 'adaptive1/*'")
    p.add_argument("--n",type=int,default=2)
    p.add_argument("--include",nargs="+",default=[])
    p.add_argument("--world",choices=EVENTS)
    p.add_argument("--end",action="store_true")
    a=p.parse_args()
    data=list(choose(a.task,a.series,a.n,a.include,a.world,a.end))
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out,data)
    print(len(data),"candidate checkpoints")

