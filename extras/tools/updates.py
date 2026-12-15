"""Offline visual guide to all existing checkpoints of the two protected continuations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import numpy as np
from tools.development import DATA,OUT,ROOT,rows,audit
from geometry import axes,distance
from extra_meet import plain
from practice import sha


def tape(folder,record):
    task=record["task"]
    with np.load(folder/f'{task}-{record["updates"]}-{record["branch"]}.npz') as z:
        q,v=z["q"],z["v"]
        origin,dt,x=int(z["appearance"]),float(z["dt"]),float(z["marker"])
        h=int(record["height_cm"])
        assert origin>0 and x==float(record["bar"])
        assert sha256(q.tobytes()+v.tobytes()).hexdigest()==record["digest"]
        skip=round(.01/dt)
        lo=origin-12*skip
        hi=min(len(q)-1,lo+320*skip)
        pts,radii,names,tick=axes(task,q[lo:hi+1])
        gap=pts[...,1].min(axis=-1)-radii
        assert tick==dt
        np.testing.assert_allclose(gap.min(axis=1),z["gap"][lo:hi+1],atol=1.e-10)
        # axes uses the first supplied pose as its horizontal origin.
        # The tape starts shortly before the cue, far beyond the blocks.
        pts[...,0]+=q[lo,0]-q[0,0]-x
        if task=="walk":
            np.testing.assert_allclose(pts[:,0,:,0].mean(axis=-1),q[lo:hi+1,0]-q[0,0]-x,atol=1.e-9)
        jump=int(record["jump"])
        if jump:
            assert distance(pts,radii,0.,h*.01).min()>=-1.e-8
        samples=pts[::skip]
        def cut(field):
            i=int(record[field])
            return round((i-lo)/skip) if i>=0 else -1
        return dict(start=round(lo*dt,3),cue=12,impact=cut("impact"),cross=cut("cross"),
                    land=cut("landed"),passed=cut("passed"),jump=jump,clean=int(record["clean"]),
                    peak=round(float(record["peak_gap"])*100,1),peakAt=cut("peak_at"),
                    flight=float(record["flight"]),hit=int(record["hit"]),
                    fellEarly=int(int(record["fell"]) and len(q)<=hi+1),
                    z=np.rint(1000*gap.min(axis=1)[::skip]).astype(int).tolist(),
                    poses=np.rint(1000*samples.reshape(len(samples),-1)).astype(int).tolist())


def build(src,out):
    audit(src)
    raw=rows(src/"branches.csv")
    vault={}
    for stats in rows(src/"summary.csv"):
        t=stats["task"]
        frames={r["branch"]:tape(src,r) for r in raw if r["source"]==stats["source"]
                and r["key"]=="81001" and r["branch"] in ("low","mid","high","under")}
        assert len(frames)==4
        if int(stats["updates"])==0:
            assert frames["high"]==frames["under"]
        for r in frames.values():
            assert r["poses"][:13]==frames["high"]["poses"][:13]
            assert r["start"]==frames["high"]["start"]
        db=vault.setdefault(t,dict(key=81001,task=t,steps=[]))
        db["steps"].append(dict(**stats,lanes=frames))
    for db in vault.values():
        l=db["steps"]
        for pair in zip(l,l[1:]):
            first,last=[s["lanes"]["high"] for s in pair]
            assert first["cross"]==last["cross"]
            stops=first["cross"]+1
            assert first["poses"][:stops]==last["poses"][:stops]
    script="window.PRACTICE="+json.dumps(plain(vault),ensure_ascii=False,separators=(",",":"),allow_nan=False)+";\n"
    out.write_text(script)
    print(out,sha(out),out.stat().st_size,"bytes")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--quick",action="store_true")
    quick=cli.parse_args().quick
    src=OUT/"checks"/"development" if quick else DATA
    build(src,src/"test.js" if quick else ROOT/"player"/"updates.js")

