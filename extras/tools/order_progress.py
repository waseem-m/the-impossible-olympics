"""Score every saved checkpoint on common starts after the comparison lock."""
import csv
from collections import defaultdict
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from survey import evaluate
from measure import export
from practice import OUT,ROOT,save,sha
from compare import verify,read,LOCK

KEYS=list(range(92601,92625))
PLAN=ROOT/"design/order.json"


def schedule(design):
    table=[]
    for job,cfg in design.items():
        task=cfg["task"]
        assert cfg["rounds"]%cfg["interval"]==0
        for r in range(0,cfg["rounds"]+1,cfg["interval"]):
            name=job+"/"+str(r)
            table.append([name,task,name,[task],["high","varied"]])
    return table


def table(rows,design,keys):
    parts=defaultdict(dict)
    for r in rows:
        job,t=r["source"].rsplit("/",1)
        assert job in design and r["task"]==design[job]["task"]
        key=int(r["key"])
        series=parts[job,int(t),r["level"]]
        assert key not in series
        series[key]=r
    references={}
    curves=[]
    roll=[]
    for job,cfg in design.items():
        t=cfg["task"]
        seed=cfg["seed"]
        for level in ("high","varied"):
            last=[]
            for step in range(0,cfg["rounds"]+1,cfg["interval"]):
                sample=parts.pop((job,step,level))
                assert sorted(sample)==keys
                if not step:
                    ref=tuple(sample[k]["digest"] for k in keys)
                    assert ref==references.setdefault((t,seed,level),ref)
                scores={m:mean(float(r[m]) for r in sample.values()) for m in ("jumps","metres","finish","all_jumps","hits")}
                meta=dict(job=job,task=t,seed=seed,order=cfg["bar_order"],level=level,n=len(keys))
                curves.append(dict(**meta,updates=step,steps=step*cfg.get("size",2048),**scores))
                last.append(scores["jumps"])
            roll.append(dict(**meta,start=last[0],finish=last[-1],
                        average=mean((a+b)/2 for a,b in zip(last,last[1:]))))
    assert not parts
    return curves,roll


def audit(folder,write=False):
    spec=read(PLAN)
    child=folder/"races"
    ticket=read(folder/"plan.json")
    assert ticket["lock"]==sha(LOCK) and ticket["config"]==sha(PLAN)
    plan=read(child/"plan.json")
    assert plan["keys"]==KEYS and plan["entries"]==schedule(spec)
    assert plan["full"] and plan["seconds"]==20
    assert all(sha(OUT/(s+".pt"))==h for s,h in plan["files"].items())
    with (child/"starts.csv").open() as f:
        curves,area=table(csv.DictReader(f),spec,KEYS)
    for col,items in (("curve",curves),("average",area)):
        path=folder/(col+".csv")
        if write:
            export(path,items)
        with path.open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in one.items()} for one in items]
    with (child/"bars.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f))==len(curves)*len(KEYS)*7
    result={str(k.relative_to(folder)):sha(k) for k in (folder/"plan.json",folder/"curve.csv",folder/"average.csv",*child.glob("*"))}
    if write:
        save(folder/"done.json",result)
    assert read(folder/"done.json")==result
    print("Verified",len(curves)*len(KEYS),"complete hurdle races at",len(curves)//2,"checkpoints",flush=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("run","check"))
    cli.add_argument("--out",type=Path,default=OUT/"checks"/"order_progress")
    cli.add_argument("-j",type=int,default=5)
    args=cli.parse_args()
    verify()
    folder=args.out
    if args.action=="run":
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/"plan.json",dict(lock=sha(LOCK),config=sha(PLAN)))
        evaluate(schedule(read(PLAN)),KEYS,folder/"races",args.j)
    audit(folder,write=args.action=="run")


if __name__=="__main__":
    main()
