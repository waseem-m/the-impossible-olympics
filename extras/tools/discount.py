"""Swimmer task audit. Compare rewards and returns on identical, recorded trajectories."""
import argparse
from collections import defaultdict
from io import BytesIO
import csv
import json
from math import isclose,sqrt
from multiprocessing import get_context
from pathlib import Path
from statistics import mean,stdev

import numpy as np
import mujoco as mj

from practice import OUT,ROOT,sha,save
from measure import export,spec,trial

DEST=OUT/"checks"/"discount"
ALL=(.99,1.)
DT=.04
SEEDS=tuple(range(11011,11016))


def jobs():
    for i,seed in enumerate(SEEDS):
        for g in ALL:
            for target,tag in [("root","root"),("body","velocity")]:
                batch=f"swim3/{tag}{i}" if g==1. else f"swim2/{tag}{i}" if i else "swim1/"+tag
                yield seed,g,target,batch+"/640"


def shape(q):
    """World coordinates of all joints and ends from the three equal-length links.

    The origin of the first link is half a metre behind its hinge. It is
    a reference in empty space when the second link bends far enough.
    """
    q=np.atleast_2d(q)
    assert q.ndim==2 and q.shape[1]==5
    root=q[:,:2]
    angles=np.cumsum(q[:,2:],axis=1)
    a,b,c=np.stack((np.cos(angles),np.sin(angles)),axis=-1).transpose(1,0,2)
    first=root+.5*a
    second=first-b
    p=np.stack((first+a,first,second,second-c),axis=1)
    mid=(p[:,:-1]+p[:,1:])*.5
    return p,mid.mean(axis=1)


def geometry():
    """Check the analytic formula against both XML inertial and collision frames."""
    m=mj.MjModel.from_xml_path(str(ROOT/"live/models/swimmer.xml"))
    assert m.nbody==4 and m.nq==5 and m.nu==2 and m.opt.timestep*4==DT
    np.testing.assert_allclose(m.body_mass[1:],m.body_mass[1])
    assert np.all(m.geom_type[1:]==int(mj.mjtGeom.mjGEOM_CAPSULE))
    d=mj.MjData(m)
    q=np.vstack((np.zeros((1,5)),np.random.default_rng(1151).uniform(-1.45,1.45,(160,5))))
    p,c=shape(q)
    for z,parts,centre in zip(q,p,c):
        d.qpos[:]=z
        mj.mj_fwdPosition(m,d)
        np.testing.assert_allclose(d.subtree_com[1,:2],centre,atol=1e-11)
        np.testing.assert_allclose(d.xipos[1:,:2],(parts[:-1]+parts[1:])/2.,atol=1e-11)
        ends=d.geom_xpos[1:,:2]+d.geom_xmat[1:][:,[2,5]]*m.geom_size[1:,1,None]
        np.testing.assert_allclose(ends,parts[:-1],atol=1.e-11)
        ends=d.geom_xpos[1:,:2]-d.geom_xmat[1:][:,[2,5]]*m.geom_size[1:,1,None]
        np.testing.assert_allclose(ends,parts[1:],atol=1.e-11)
    return len(q)


def score(body,root,cost,g):
    """Distance equivalent of the return, with the actual command penalty."""
    n=len(cost)
    assert n>0 and len(body)==len(root)==n+1 and body[0]==root[0]==0. and 0<=g<=1.
    gamma=g**np.arange(n)
    yr=float(np.sum(gamma*(np.diff(root)-cost)))
    yc=float(np.sum(gamma*(np.diff(body)-cost)))
    d=root-body
    early=(1.-g)*float(gamma[:-1]@d[1:-1])
    terminal=float(gamma[-1]*d[-1])
    assert isclose(yr-yc,early+terminal,rel_tol=1e-10,abs_tol=2.e-11)
    return dict(score_root=yr,score_body=yc,offset=yr-yc,during=early,terminal=terminal)


def record(job,key,*,view=False):
    seed,g,target,source=job
    path,cfg=spec("pool",source)
    assert cfg.get("inputs","base")=="base" and cfg["seed"]==seed and cfg["rounds"]==640
    assert cfg.get("gamma",.99)==g and bool(cfg.get("root"))==(target=="root")
    assert not cfg.get("drift") and cfg.get("factor",1.)==1.
    buf=BytesIO()
    result,b=trial(path,cfg,key,"pool",record=buf)
    assert not b and result["finish"] and result["seconds"]==20.
    buf.seek(0)
    with np.load(buf) as z:
        assert float(z["dt"])==.01
        q=z["qpos"]
        trace=z["metres"]
        u=z["actions"]
        np.testing.assert_array_equal(u,z["ctrl"])
    assert q.shape==(2001,5) and trace.shape==(501,2) and u.shape==(500,2)
    p,centre=shape(q)
    trace2=centre-centre[0]
    np.testing.assert_allclose(trace2[::4],trace,rtol=1.e-11,atol=1.e-11)
    body=trace[:,0]
    root=q[::4,0]-q[0,0]
    assert isclose(root[-1],result["root"]) and isclose(body[-1],result["metres"])
    cost=DT*.0001*np.array([float(a@a) for a in u])
    tape=dict(seed=seed,training=g,objective=target,source=source,key=key,
              digest=result["digest"],body=body[-1],root=root[-1],drift=result["rms_drift"],
              first_body=body[25],first_root=root[25])
    rows=[]
    for discount in ALL:
        summary=score(body,root,cost,discount)
        if discount==1.:
            assert abs(DT*result["reward"]-summary["score_"+target])<2e-7
        rows.append(dict(**tape,discount=discount,**summary))
    if not view:
        return rows
    # Every second solver tick for the body. Returns change only on
    # *completed* 40 ms motor periods, even on an intermediate video tick.
    axes=np.concatenate(((p-centre[0]).reshape(2001,-1),q[:,:2]-centre[0],trace2),axis=1)[::2]
    assert np.max(abs(axes))<32.
    import base64
    payload=base64.b64encode(np.rint(axes*1000).astype("<i2").tobytes()).decode("ascii")
    exact=np.column_stack((body,root,np.r_[0.,cost]))
    return rows,dict(seed=seed,training=g,objective=target,source=source,digest=tape["digest"],
                     key=key,poses=payload,values=np.round(exact,11).tolist(),final=rows)


def verify_case(job):
    args,standard=job
    rows=record(args,int(standard["key"]))
    for r in rows:
        assert r["digest"]==standard["digest"] and r["source"]==standard["source"]
        assert r["body"]==float(standard["metres"]) and r["root"]==float(standard["root"])
        assert r["drift"]==float(standard["rms_drift"])
    return rows


METRICS=("body","root","drift","first_body","first_root","score_root","score_body","offset","during","terminal")


def summaries(rows,keys):
    groups=defaultdict(dict)
    for r in rows:
        i=int(r["seed"]),float(r["training"]),r["objective"],float(r["discount"])
        k=int(r["key"])
        assert k not in groups[i]
        groups[i][k]=r
    assert len(groups)==40
    priors={}
    seed_means=[]
    for seed,g,target,source in jobs():
        for discount in ALL:
            idx=seed,g,target,discount
            v=groups[idx]
            assert sorted(v)==list(keys)
            assert all(r["source"]==source for r in v.values())
            q=dict(seed=seed,training=g,objective=target,source=source,discount=discount,n=len(keys))
            for col in METRICS:
                q[col]=mean(float(r[col]) for r in v.values())
            priors[idx]=q
            seed_means.append(q)
    def contrast(name,setting,discount,a,b):
        for field in METRICS:
            vals=[priors[s,*a,discount][field]-priors[s,*b,discount][field] for s in SEEDS]
            yield dict(question=name,fixed=setting,discount=discount,metric=field,
                       **{f"seed{s}":v for s,v in zip(SEEDS,vals)},
                       difference=mean(vals),sd=stdev(vals),minimum=min(vals),maximum=max(vals))
    pairs=[]
    for d in ALL:
        for g in ALL:
            pairs.extend(contrast("body_minus_root",g,d,(g,"body"),(g,"root")))
        for t in ("body","root"):
            pairs.extend(contrast("1_minus_099",t,d,(1.,t),(.99,t)))
    return seed_means,pairs


def run(out,workers,check):
    from compare import KEYS,DEST as COMPARE,verify
    verify()
    count=geometry()
    file=COMPARE/"pool/starts.csv"
    assert sha(file)==json.loads((file.parent/"checked.json").read_text())["hashes"]["starts.csv"]
    with file.open() as handle:
        rows=list(csv.DictReader(handle))
    refs={(r["source"],int(r["key"])):r for r in rows}
    work=[(j,refs[j[3],k]) for j in jobs() for k in KEYS]
    if check:
        proof=json.loads((out/"done.json").read_text())
        assert proof["poses"]==count and proof["replayed"]==len(work) and proof["table"]==sha(file)
        for name,digest in proof["files"].items():
            assert sha(out/name)==digest
        with (out/"tapes.csv").open() as handle:
            tapes=list(csv.DictReader(handle))
        for r in tapes:
            assert r["digest"]==refs[r["source"],int(r["key"])]["digest"]
        means,pairs=summaries(tapes,KEYS)
        for data,name in ((means,"seeds"),(pairs,"pairs")):
            with (out/(name+".csv")).open() as handle:
                assert list(csv.DictReader(handle))==[{k:str(v) for k,v in r.items()} for r in data]
    else:
        out.mkdir(parents=True,exist_ok=False)
        with get_context("fork").Pool(workers) as pool:
            tapes=[r for j in pool.imap(verify_case,work,chunksize=8) for r in j]
        means,pairs=summaries(tapes,KEYS)
        export(out/"tapes.csv",tapes)
        export(out/"seeds.csv",means)
        export(out/"pairs.csv",pairs)
        save(out/"done.json",dict(replayed=len(work),poses=count,table=sha(file),
             files={p.name:sha(p) for p in out.glob("*.csv")}))
    print(len(work),"swimming tapes,",len(tapes),"returns compared to both points")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--check",action="store_true")
    p.add_argument("--geometry",action="store_true")
    p.add_argument("--dest",type=Path,default=DEST)
    a=p.parse_args()
    if a.geometry:
        print(geometry(),"geometries")
        for case in list(jobs())[:2]:
            print(record(case,81001)[0])
    else:
        run(a.dest,a.j,a.check)
