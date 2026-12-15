"""What remains of these policies if a motor command lasts longer? Development only."""
import argparse
import csv
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from measure import trial,spec,export
from practice import OUT,save,sha


def check(job):
    source,period,key=job
    f,c=spec("walk",source)
    c={**c,"hold":period}
    r,_=trial(f,c,key,"walk","high")
    return dict(source=source,period=period,**r)


def collect(dest,n,jobs,names):
    assert 1<=n<=32
    dest.mkdir(parents=True,exist_ok=False)
    plan=[(s,p,k) for s in names for p in (1,2,3) for k in range(91001,91001+n)]
    save(dest/"plan.json",dict(tests=plan,hashes={s:sha(spec("walk",s)[0]) for s in names}))
    with get_context("fork").Pool(jobs) as pool:
        rows=list(pool.imap(check,plan))
    export(dest/"starts.csv",rows)
    for s in names:
        for p in (1,2,3):
            sample=[r for r in rows if r["source"]==s and r["period"]==p]
            print(f"{s:<29} {p*8:02} ms", *(f"{mean(r[k] for r in sample):5.2f}" for k in
                                  ("seconds","metres","finish","jumps","clean")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("-n",type=int,default=8)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("names",nargs="+")
    a=p.parse_args()
    collect(a.dest,a.n,a.j,a.names)

