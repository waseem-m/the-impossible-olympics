"""Cache exact opponents by course. A failed opponent remains in the pool."""
import argparse
import csv
from multiprocessing import get_context
from time import monotonic
from functools import partial
from sprint80.margin import clearance
from sprint80.race import ROOT, race, BANK, FAMILIES, layout


def run(args,check=False):
    name,key,family,read,old = args
    r,e = race(name,key,family,read,old)
    extra = (clearance(e) if r["time"] else ["",""]) if check else []
    return [name,key,family,read,int(old),r["time"],r["jumps"],r["reason"],e.stop,
            round(e.trace[e.stop,0]-e.x0,5),e.detail[-1]["check"]]+extra


def write(path,jobs,workers,check=False):
    start = monotonic()
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',newline='') as f,get_context("fork").Pool(workers) as p:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("name,key,family,read,old,time,jumps,reason,stop,x,check".split(",")+(["audit","nearest_mm"] if check else []))
        for i,row in enumerate(p.imap(partial(run,check=check),jobs,chunksize=3),1):
            w.writerow(row)
            if i%200==0 or i==len(jobs):
                f.flush()
                print(i,len(jobs),round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--workers",type=int,default=14)
    ap.add_argument("--start",type=int,default=250100)
    ap.add_argument("--n",type=int,default=40)
    ap.add_argument("--pool",nargs="+")
    args=ap.parse_args()
    plans = ([(n,'true',False) for n in args.pool] if args.pool else
             [(n,'true',False) for n in BANK]+[("vault",v,False) for v in (12,20,26,32,36,40)]
             +[("vault","true",True)])
    jobs=[(n,k,f,v,o) for k in range(args.start,args.start+args.n)
          for f in FAMILIES for n,v,o in plans]
    write(ROOT/(args.name+".csv"),jobs,args.workers)
