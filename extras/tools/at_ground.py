"""Independent capsule geometry on the high races. Never changes a verdict.

The reconstructed capsule extrema can fall below the nominal ground under
load with soft contact. Report that separately from penetration of a hurdle.
"""
import argparse
import csv
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from compare import DEST,verify,KEYS
from geometry import axes,distance,verify_flight
from tools.between import sweep
from measure import spec,trial,export
from practice import OUT,save,sha

def inspect(case):
    run,records=case
    task=run["task"]
    ident=f'{task}/{run["label"]}/{run["key"]}'
    assert task in ("cat","walk") and run["level"]=="high"
    file,cfg=spec(task,run["source"])
    tape=BytesIO()
    row,detail=trial(file,cfg,int(run["key"]),task,"high",record=tape)
    assert row["digest"]==run["digest"] and int(run["jumps"])==row["jumps"]
    assert len(detail)==len(records)==7
    for a,b in zip(detail,records):
        assert all(str(v)==b[k] for k,v in a.items())
    tape.seek(0)
    with np.load(tape) as z:
        q=z["qpos"]
        dt=float(z["dt"])
    p,radii,parts,step=axes(task,q)
    assert step==dt==(.01 if task=="cat" else .002)
    floor=p[...,1].min(axis=2)-radii
    gap=floor.min(axis=1)
    max_pen,k=np.unravel_index(floor.argmin(),floor.shape)
    mask=gap<0.
    depth_mm=np.maximum(0.,-gap*1000)
    common={k:run[k] for k in ("task","label","source","key")}
    result=dict(**common,run=ident,ticks=len(q),seconds=row["seconds"],finish=row["finish"],
                steps_with_overlap=int(mask.sum()),min_gap_mm=1000*gap[max_pen],
                lowest=parts[k],when_s=max_pen*dt,overlap_p99_mm=np.percentile(depth_mm,99),
                over10=int((depth_mm>10).sum()),over50=int((depth_mm>50).sum()),
                jumps=row["jumps"],digest=row["digest"])
    events=[]
    for b in detail:
        where,h=b["x"],b["height"]
        # A separate calculation based on joint and body transforms. No
        # contact array or rendered sprite enters this distance.
        dist=distance(p,radii,where,h)
        t,j=np.unravel_index(dist.argmin(),dist.shape)
        sep=dist[t,j]
        behind=(p[:,:,:,0].min(axis=2)-radii).min(axis=1)
        passed=bool((behind>where+.055).any())
        impact=b["hit"]>=0
        assert passed==(b["passed"]>=0),(ident,b)
        assert b["clean"]==int(passed and not impact)
        if sep< -1.e-8:
            assert impact,(ident,b,sep)
        if b["jump"]:
            assert sep>=-1.e-8 and passed and not impact
            verify_flight(gap,dt,b)
            assert b["check"]==b["land"]+round(.2/dt)<len(q)
        events.append(dict(**common,bar=b["bar"],height_cm=round(h*100),cross=b["cross"],
            near_mm=sep*1000,closest=parts[j],at_s=dt*t,passed=int(passed),collision=int(impact),
            penetration=int(sep< -1.e-8),verified=b["jump"],force=b["force"],
            **(sweep(task,q,where,h,dist) if b["jump"] else {})))
    assert sum(r["verified"] for r in events)==row["jumps"]
    return result,events


def load(folder):
    def rows(f):
        with (folder/f).open() as stream:
            return list(csv.DictReader(stream))
    bars={}
    for b in rows("bars.csv"):
        bars.setdefault((b["label"],b["key"],b["level"]),[]).append(b)
    for r in rows("starts.csv"):
        if r["level"]=="high":
            yield r,bars[(r["label"],r["key"],r["level"])]


def report(races,bars):
    def mm(x):
        return round(float(x),4)
    for task,label in dict.fromkeys((r["task"],r["label"]) for r in races):
        rr=[r for r in races if (r["task"],r["label"])==(task,label)]
        bb=[r for r in bars if (r["task"],r["label"])==(task,label)]
        v=[r["near_mm"] for r in bb if r["verified"]]
        total=sum(r["ticks"] for r in rr)
        assert len(bb)==len(rr)*7 and len({r["source"] for r in rr})==1
        yield dict(task=task,label=label,source=rr[0]["source"],n=len(rr),jumps=len(v),
                closest_jump_mm=mm(min(v)) if v else None,
                median_jump_mm=mm(np.median(v)) if v else None,
                separated=sum(r.get("interpolation")=="separated" for r in bb),
                sweep_overlap=sum(r.get("interpolation")=="overlap" for r in bb),
                unresolved=sum(r.get("interpolation")=="unresolved" for r in bb),
                extra_poses=sum(r.get("extra_poses",0) for r in bb),
                jump_overlap=sum(r["penetration"] for r in bb if r["verified"]),
                solid_contacts=sum(r["collision"] for r in bb),
                contacts_with_overlap=sum(r["penetration"] for r in bb),
                total_ticks=total,ground_overlaps=sum(r["steps_with_overlap"] for r in rr),
                floor_deepest_mm=mm(max(0.,-min(r["min_gap_mm"] for r in rr))),
                median_max_mm=mm(np.median([max(0.,-r["min_gap_mm"]) for r in rr])),
                over10=sum(r["over10"] for r in rr),over50=sum(r["over50"] for r in rr))


def main(out,workers,preview=None):
    if preview:
        items=[]
        for source,folder in (("reserve/again/384","walk11"),("flight/focus/128","walk11"),("flying/gauge/384","cat7")):
            jobs=[(r,b) for r,b in load(OUT/"selection"/folder) if r["source"]==source][:4]
            assert len(jobs)==4
            items+=jobs
    else:
        verify()
        items=[]
        for task in ("cat","walk"):
            cases=[(r,b) for r,b in load(DEST/task) if r["label"] in ("race","teach")]
            for tag in ("race","teach"):
                assert sorted(int(r["key"]) for r,b in cases if r["label"]==tag)==KEYS
            items+=cases
    assert not out.exists()
    with get_context("fork").Pool(workers) as pool:
        raw=list(pool.imap(inspect,items,chunksize=1))
    runs=[p for p,q in raw]
    details=[b for p,q in raw for b in q]
    out.mkdir(parents=True)
    export(out/"runs.csv",runs)
    export(out/"bar_distances.csv",details)
    export(out/"geometry.csv",list(report(runs,details)))
    save(out/"done.json",dict(preview=preview,files={p.name:sha(p) for p in sorted(out.glob("*.csv"))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=3)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    main(a.out or OUT/"checks"/("ground_preview" if a.preview else "ground"),a.j,a.preview)
