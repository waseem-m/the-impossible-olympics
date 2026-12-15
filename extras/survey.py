"""Policy comparisons on matched development courses. One saved row per start."""
import argparse
from collections import defaultdict
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean,median
from practice import ROOT, OUT, save, sha
from measure import assess, export, spec
from running import EVENTS


def pool_runs():
    yield "old point","pool","Root"
    yield "old body","pool","COM"
    yield "longer","pool","swim1/more/640"
    for k in range(5):
        for method in ("root","velocity","lane","driftFree"):
            if k or method=="driftFree":
                yield f"{method}{k}","pool",f"swim2/{method}{k}/640"
            else:
                yield method+"0","pool",f"swim1/{method}/640"


def tests(entry):
    label,task,source,*tail=entry
    events=tail[0] if tail else EVENTS if task=="physics" else (task,)
    levels=tail[1] if len(tail)>1 else ("high",) if task in ("cat","walk") else (None,)
    for ev in events:
        for height in levels:
            yield label,task,source,ev,height


def inventory(table):
    files={}
    for entry in table:
        path,cfg=spec(entry[1],entry[2])
        files[entry[2]]=sha(path)
    return files


def evaluate(table,keys,out,workers=4,full=True,seconds=20):
    table=list(table)
    keys=tuple(keys)
    assert len(keys)==len(set(keys))
    pl=[job for entry in table for job in tests(entry)]
    assert len(pl)==len(set(pl))
    labels={(a,b,d,e) for a,b,c,d,e in pl}
    assert len(pl)==len(labels),"Repeated label"
    checks=inventory(table)
    jobs=[(a,b,c,key,d,e,seconds,full) for key in keys for a,b,c,d,e in pl]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"plan.json",dict(entries=table,keys=keys,seconds=seconds,full=full,
                              files=checks,rows=len(jobs)))
    with get_context("fork").Pool(min(len(jobs),workers)) as pool:
        rows=[]
        bars=[]
        for r,detail in pool.imap(assess,jobs,chunksize=1):
            rows.append(r)
            bars.extend(detail)
            if len(rows)%100==0:
                print(out.name,len(rows),"/",len(jobs),flush=True)
    assert inventory(table)==checks
    export(out/"starts.csv",rows)
    export(out/"bars.csv",bars)
    report(out)
    save(out/"done.json",dict(rows=len(rows),gates=len(bars),starts=sha(out/"starts.csv")))
    return rows


def report(out):
    rows=list(csv.DictReader((out/"starts.csv").open()))
    groups=defaultdict(list)
    keys=("task","event","label","source","level","duration")
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    def summarize(z):
        y={"n":len(z)}
        for k in z[0]:
            if k not in (*keys,"key","digest") and z[0][k]!="":
                v=[float(r[k]) for r in z]
                y[k]=mean(v)
                if k in ("metres","seconds","jumps","clean","rms_drift"):
                    y["median_"+k]=median(v)
                    y["min_"+k]=min(v)
                    y["max_"+k]=max(v)
        return y
    export(out/"summary.csv",[dict(**dict(zip(keys,k)),**summarize(z)) for k,z in groups.items()])


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("roster",help="JSON entries or 'pool'")
    p.add_argument("--start",type=int,default=91001)
    p.add_argument("-n",type=int,default=24)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--seconds",type=int,choices=(20,40,60,80,100),default=20)
    return p.parse_args()


if __name__=="__main__":
    args=options()
    entries=list(pool_runs()) if args.roster=="pool" else json.loads(Path(args.roster).read_text())
    if not (90000<=args.start<93000 and args.start+args.n<=93000):
        raise ValueError("Use the validation block for exploratory comparisons.")
    evaluate(entries,range(args.start,args.start+args.n),args.out,args.j,not args.fast,args.seconds)
