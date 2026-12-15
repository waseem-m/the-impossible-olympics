"""Clock information and repeated jumps. Dedicated diagnostic, never a race."""
from argparse import ArgumentParser
from itertools import product
from multiprocessing import get_context
from statistics import mean
from pathlib import Path
from io import BytesIO
import numpy as np
from measure import spec,trial,export
from practice import OUT,save,sha

SOURCES=("horizon/fast/128","stride/adjust/128","reserve/again/384","reserve/again/1792")
FLOORS=(0.,.5,.75,1.)


def one(job):
    source,key=job
    path,cfg=spec("walk",source)
    assert not cfg.get("clock_floor") and cfg.get("hold",1)==1
    rows=[]
    bars=[]
    for floor in FLOORS:
        out=BytesIO()
        row,jumps=trial(path,dict(cfg,clock_floor=floor),key,"walk","high",record=out)
        out.seek(0)
        with np.load(out) as f:
            q=f["qpos"]
            u=f["actions"]
        if not floor:
            ref,orig=q,u
        else:
            same=int(2500*(1.-floor))+1
            if len(orig)<=same:
                assert rows[0]["digest"]==row["digest"]
            assert np.array_equal(ref[:same*4+1],q[:same*4+1])
            assert np.array_equal(orig[:same],u[:same])
        assert len(jumps)==7
        rows.append(dict(source=source,floor=floor,**row))
        bars.extend(dict(source=source,floor=floor,key=key,**r) for r in jumps)
    return rows,bars


def main():
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT/"selection"/"clock")
    p.add_argument("-j",type=int,default=2)
    opt=p.parse_args()
    d=opt.out
    d.mkdir(exist_ok=False)
    keys=list(range(92001,92025))
    save(d/"plan.json",dict(keys=keys,sources={s:sha(spec("walk",s)[0]) for s in SOURCES},floors=FLOORS))
    rows=[]
    bars=[]
    with get_context("spawn").Pool(opt.j) as pool:
        for i,(r,b) in enumerate(pool.imap(one,product(SOURCES,keys)),1):
            rows+=r
            bars+=b
            if i%12==0:
                print(i,"/ 96",flush=True)
    export(d/"starts.csv",rows)
    export(d/"bars.csv",bars)
    summary=[]
    for s,f in product(SOURCES,FLOORS):
        sample=[r for r in rows if r["source"]==s and r["floor"]==f]
        assert [r["key"] for r in sample]==keys
        info={k:round(mean(r[k] for r in sample),5) for k in ("jumps","hits","finish","metres","seconds")}
        record=dict(source=s,floor=f,n=len(sample),**info)
        summary.append(record)
        print(record,flush=True)
    export(d/"summary.csv",summary)
    save(d/"done.json",{name:sha(d/name) for name in ("starts.csv","bars.csv","plan.json","summary.csv")})


if __name__=="__main__":
    main()

