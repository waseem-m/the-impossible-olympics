"""Explain changes in peak clearance using actual rigid-body masses and posture."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean,stdev
from math import isclose,sqrt
import argparse
import csv
import json
import numpy as np
import mujoco as mj
from running import compile_track,GEOMS,WALK_GEOMS
from measure import export
from practice import OUT,sha,save

AUDIT=OUT/"checks"/"classroom"
DEST=OUT/"checks"/"posture"


@lru_cache(None)
def anatomy(task):
    assert task in ("cat","walk")
    # Rebuild in a model with no static obstacles. All moving parts retain
    # their physical dimensions and inertial frames.
    m=compile_track(task=="cat",(),0.)
    labels=GEOMS if task=="cat" else WALK_GEOMS
    ids=np.array([m.geom(n).id for n in labels])
    assert np.all(m.geom_type[ids]==int(mj.mjtGeom.mjGEOM_CAPSULE))
    assert m.body_mass[0]==0. and m.body_parentid[1]==0 and np.all(m.body_parentid[2:]>0)
    weights=m.body_mass/m.body_mass.sum()
    return m,ids,weights,labels


def peak_pose(task,entry,q):
    """Measure at the full-rate pose, independently of video sampling."""
    m,ids,weights,names=anatomy(task)
    signed_fields=("com_z","signed_gap","down","correction","maximum_z","peak_time")
    # Same ±1 m window and first exit as probe.take. Missing windows do
    # not define a location for the centre of mass.
    x=q[:,0]-q[0,0]-float(entry["bar"])
    right=np.flatnonzero(x>1.)
    stop=int(right[0]) if len(right) else len(q)
    near=np.flatnonzero(abs(x[:stop])<=1.)
    k=int(entry["peak_at"])
    if not len(near):
        assert k==-1 and float(entry["peak_gap"])==0.
        return None,dict(where=0,lowest="",**{n:None for n in signed_fields})
    assert k in near
    d=mj.MjData(m)
    zs=np.empty(len(near))
    gaps=np.empty_like(zs)
    half=m.geom_size[ids,1]
    radius=m.geom_size[ids,0]
    for t,idx in enumerate(near):
        d.qpos[:]=q[idx]
        mj.mj_fwdPosition(m,d)
        zs[t]=d.subtree_com[1,2]
        gaps[t]=(d.geom_xpos[ids,2]-abs(d.geom_xmat[ids,8])*half-radius).min()
    assert k==int(near[np.argmax(gaps)])
    assert abs(max(0.,float(gaps.max()))-float(entry["peak_gap"]))<1.e-10
    d.qpos[:]=q[k]
    mj.mj_fwdPosition(m,d)
    c=weights@d.xipos
    np.testing.assert_allclose(c,d.subtree_com[1],rtol=1.e-12,atol=1.e-12)
    origin=np.array([q[0,0]+float(entry["bar"]),0.])
    seg=half[:,None]*d.geom_xmat[ids][:,[2,8]]
    a=d.geom_xpos[ids][:,[0,2]]-origin
    lines=np.stack((a-seg,a+seg),axis=1)
    level=lines[:,:,1]-radius[:,None]
    part,end=np.unravel_index(level.argmin(),level.shape)
    gap=float(level[part,end])
    assert abs(gap-float(gaps.max()))<1.e-10
    centre=float(c[2])
    fields=dict(where=1,lowest=names[part],com_z=centre,signed_gap=gap,
                down=centre-gap,correction=max(0.,-gap),maximum_z=float(zs.max()),
                peak_time=k*m.opt.timestep)
    assert fields["down"]>=0 and fields["maximum_z"]>=centre-1.e-10
    # 10 micrometres for drawing. Only unrounded physical values feed the table.
    pose=dict(points=np.round(lines.reshape(-1),5).tolist(),centre=np.round(c[[0,2]]-origin,5).tolist(),
              lowest=round(float(lines[part,end,0]),5),floor=round(gap,5),time=round(fields["peak_time"],5))
    return pose,fields


def component(a,b):
    """40 minus 12, at each approach's own instant of peak floor gap, in cm."""
    result={}
    for row in (a,b):
        assert int(row["where"])
        raw=float(row["signed_gap"])
        assert isclose(float(row["com_z"])-float(row["down"]),raw,abs_tol=1e-9)
        assert isclose(float(row["correction"]),max(0.,-raw),abs_tol=1e-9)
        assert isclose(float(row["peak_gap"]),max(0.,raw),abs_tol=1e-9)
    for name,col,sign in [("gap","peak_gap",1),("centre","com_z",1),("reach","down",-1),
                          ("floor","correction",1),("apex","maximum_z",1)]:
        result[name]=sign*100*(float(b[col])-float(a[col]))
    assert isclose(result["gap"],sum(result[s] for s in ("centre","reach","floor")),abs_tol=1e-8)
    return result


def process(rows,keys):
    groups=defaultdict(dict)
    for row in rows:
        key=(row["task"],row["label"],row["source"])
        index=int(row["key"]),row["branch"]
        assert index not in groups[key]
        groups[key][index]=row
    assert len(groups)==4
    pairs=[]
    stats=[]
    for (task,role,src),table in sorted(groups.items()):
        for title,l,h in (("marker","mark12","mark40"),("two_jumps","low","high")):
            head=dict(task=task,role=role,source=src,condition=title)
            use=[]
            for k in keys:
                a,b=table[k,l],table[k,h]
                assert a["pre"]==b["pre"] and int(a["reading_cm"])==12 and int(b["reading_cm"])==40
                assert int(a["collision"])==int(b["collision"])==int(title=="two_jumps")
                available=int(a["where"])==int(b["where"])==1
                both=title=="two_jumps" and int(a["jump"])==int(b["jump"])==1
                if both:
                    assert available
                include=available and (title=="marker" or both)
                r=dict(**head,key=k,both_windows=int(available),included=int(include))
                if include:
                    r.update(component(a,b))
                    use.append(r)
                pairs.append(r)
            series=dict(**head,total=len(keys),n=len(use))
            for col in ("gap","centre","reach","floor","apex"):
                y=[a[col] for a in use]
                series[col+"_cm"]=mean(y) if y else None
                series["se_"+col+"_cm"]=stdev(y)/sqrt(len(y)) if len(y)>1 else None
            stats.append(series)
    return pairs,stats


def audit(folder,out,practice=False,check=False):
    file=folder/"audit.csv"
    proof=json.loads((folder/"done.json").read_text())
    assert sha(file)==proof["audit"]
    with file.open() as handle:
        rows=list(csv.DictReader(handle))
    if practice:
        assert json.loads((folder/"plan.json").read_text())["practice"]
        keys=[91001,91004,91008,91012]
    else:
        from compare import KEYS,verify
        from tools.classroom import lookup,check as matches
        verify()
        matches(lookup(),rows)
        keys=KEYS
    assert len(rows)==proof["n"]==len(keys)*40
    pairs,stats=process(rows,keys)
    if check:
        details=json.loads((out/"done.json").read_text())
        assert details["input"]==sha(file) and details["practice"]==practice
        for src,items in (("pairs.csv",pairs),("summary.csv",stats)):
            assert details[src]==sha(out/src)
            with (out/src).open() as f:
                saved=list(csv.DictReader(f))
            assert len(items)==len(saved)
            for row,p in zip(saved,items):
                assert row=={k:"" if p.get(k) is None else str(p[k]) for k in row}
    else:
        out.mkdir(parents=True,exist_ok=False)
        export(out/"pairs.csv",pairs)
        export(out/"summary.csv",stats)
        save(out/"done.json",dict(input=sha(file),practice=practice,
              **{s:sha(out/s) for s in ("pairs.csv","summary.csv")}))
    print(len(pairs),"posture comparisons,",len(stats),"groups")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--practice",type=Path,help="Practice replay directory, separate from final results")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.practice:
        audit(args.practice/"evidence",args.practice/"posture",True,args.check)
    else:
        audit(AUDIT,DEST,False,args.check)
