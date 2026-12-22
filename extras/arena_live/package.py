"""Export original poses with exact limb lengths and measured joint rotations."""
import argparse
import base64
import json
from multiprocessing import get_context
from pathlib import Path
import time
import mujoco as mj
import numpy as np

from arena_live.capture import BASE,OUT,KEYS,GAMES,SECONDS,roster,runners,description,capture,sha
from meet import capsules

FPS = 50
SCALE = 4000
ANGLE = 9600


def rig(e,pool):
    """All three models have two root slides and a hinge at every moving body."""
    m = e.model
    ids = np.arange(1,m.ngeom) if pool else e.ids
    axes = [0,1 if pool else 2]
    d = mj.MjData(m)
    mj.mj_fwdPosition(m,d)
    bodies = m.jnt_bodyid[2:]
    np.testing.assert_array_equal(bodies,np.arange(1,m.nbody))
    parent = m.body_parentid[bodies]-1
    assert parent[0]==-1 and all(0<=parent[i]<i for i in range(1,len(bodies)))
    points = d.xanchor[2:][:,axes]
    bones = m.geom_bodyid[ids]-1
    body = capsules(m,d,ids,axes,[0.,0.])
    mat = d.xmat[1:].reshape(-1,3,3)
    theta = np.arctan2(mat[:,axes[1],0],mat[:,0,0])
    joints = [[int(p),*(v-points[p] if p>=0 else [0.,0.])] for p,v in zip(parent,points)]
    limbs = [[int(j),*(v-points[j]).ravel()] for j,v in zip(bones,body)]
    return dict(joints=joints,limbs=limbs),theta,ids,axes


def unpack(encoded):
    raw = np.frombuffer(base64.b64decode(encoded["samples"]),dtype="<i2")
    width = 3+len(encoded["rig"]["joints"])
    z = raw.astype(float).reshape(-1,width)
    z[:,:3] = np.cumsum(z[:,:3],axis=0)/SCALE
    z[:,3:] /= ANGLE
    def rotate(j,x,y):
        c,s = np.cos(z[:,3+j]),np.sin(z[:,3+j])
        return np.stack([x*c-y*s,y*c+x*s],axis=1)
    joint = [z[:,:2]]
    for j,x,y in encoded["rig"]["joints"][1:]:
        joint.append(joint[j]+rotate(j,x,y))
    p = [[joint[j]+rotate(j,x,y),joint[j]+rotate(j,u,v)]
         for j,x,y,u,v in encoded["rig"]["limbs"]]
    return z[:,2],np.array(p).transpose(2,0,1,3)


def project(tape):
    e = tape.e
    pool = tape.event=="pool"
    skeleton,theta,ids,axes = rig(e,pool)
    offset = [e.x0,e.y0 if pool else 0.]
    step = round(1/(FPS*tape.dt))
    assert abs(step*tape.dt-1/FPS)<1e-10
    end = len(tape.q)-1
    index = list(range(0,end,step))+[end]
    d = mj.MjData(e.model)
    actual,raw = [],[]
    for i in index:
        d.qpos[:] = tape.q[i]
        mj.mj_fwdPosition(e.model,d)
        mat = d.xmat[1:].reshape(-1,3,3)
        a = np.arctan2(mat[:,axes[1],0],mat[:,0,0])-theta
        pivot = d.xanchor[2,axes]-offset
        raw.append([*pivot,tape.distance[i],*((a+np.pi)%(2*np.pi)-np.pi)])
        actual.append(capsules(e.model,d,ids,axes,offset))
    values = np.asarray(raw)
    values[:,:3] = np.diff(np.rint(values[:,:3]*SCALE),axis=0,prepend=np.zeros((1,3)))
    values[:,3:] = np.rint(values[:,3:]*ANGLE)
    assert abs(values).max()<32768
    samples = base64.b64encode(values.astype("<i2").tobytes()).decode()
    flags = [dict(x=b["x"],h=b["height"],jump=b["jump"],
                  check=round(b["check"]*tape.dt,5) if b["check"]>=0 else -1,
                  hit=round(b["hit"]*tape.dt,5) if b["hit"]>=0 else -1)
             for b in tape.bars]
    result = dict(**tape.outcome,rig=skeleton,bars=flags,samples=samples)
    distance,poses = unpack(result)
    error = float(np.max(abs(poses-np.asarray(actual))))
    assert np.max(abs(distance-tape.distance[index]))<=.000126
    assert error<.0005, (tape.name,error)
    result.update(error_um=round(error*1e6,2),frames=len(index))
    return result


def one(job):
    return project(capture(job))


def background():
    import cv2 as cv
    from track import layers,pool_background
    def jpg(arr):
        ok,data = cv.imencode(".jpg",arr,[cv.IMWRITE_JPEG_QUALITY,89])
        assert ok
        return "data:image/jpeg;base64,"+base64.b64encode(data).decode()
    art = []
    for k in range(4):
        sky,rail,floor = layers(k)
        art.append([jpg(np.vstack([cv.resize(sky[92:],(1980,340)),rail[:,:1980]])),
                    jpg(cv.resize(floor,(1500,380),interpolation=cv.INTER_AREA))])
    return dict(art=art,water=jpg(pool_background()))


def generate(keys,workers):
    if not 1<=len(keys)<=6 or len(set(keys))!=len(keys):
        raise ValueError("Use one to six unique starting keys")
    roster()
    allruns = {}
    jobs = [(g,n,k) for k in keys for g in GAMES for n in runners(g)]
    start = time.monotonic()
    with get_context("fork").Pool(workers) as pool:
        for i,r in enumerate(pool.imap(one,jobs),1):
            k,g,n = r["key"],r["game"],r["name"]
            allruns.setdefault(k,{}).setdefault(g,{})[n] = r
            if i%10==0 or i==len(jobs):
                print(i,len(jobs),round(time.monotonic()-start,1),flush=True)
    athletes = {n:description(n) for n in roster()}
    for key,races in allruns.items():
        for body in ("cat","walk","pool"):
            starts = {v["initial"] for table in races.values() for n,v in table.items()
                      if athletes[n]["body"]==body}
            assert len(starts)==1,(key,body)
        hurdles = {tuple((u["x"],u["h"]) for u in v["bars"]) for v in races["hurdles"].values()}
        assert len(hurdles)==1 and len(next(iter(hurdles)))==7
    return dict(tapes=allruns,roster=athletes,games=GAMES,seconds=SECONDS,keys=keys,
                fps=FPS,scale=SCALE,angle=ANGLE,**background())


def save(dest,pack):
    html = (BASE/"player.html.in").read_text()
    assert html.count("ARENA_SOURCE")==1
    media = {**pack}
    details = {k:media.pop(k) for k in ("water","art","tapes")}
    audit = []
    for games in details["tapes"].values():
        for table in games.values():
            for r in table.values():
                audit.append({k:v for k,v in r.items() if k not in ("rig","samples")})
    target = dest/"Arena.html"
    source = json.dumps(pack,allow_nan=False,separators=(",",":"))
    target.write_text(html.replace("ARENA_SOURCE",source))
    media.update(races=audit,file=target.name,sha256=sha(target))
    (dest/"races.json").write_text(json.dumps(media,indent=2,allow_nan=False)+"\n")
    print(target,target.stat().st_size,"bytes",len(audit),"lanes")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys",type=int,nargs="+",default=KEYS)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--folder",default="classroom")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--capture-only",action="store_true")
    a = p.parse_args()
    target = OUT/a.folder
    target.mkdir(parents=True,exist_ok=True)
    data = target/"lanes.json"
    if a.refresh:
        payload = json.loads(data.read_text())
    else:
        if data.exists():
            raise FileExistsError("Choose a new output folder or refresh this player")
        payload = generate(list(a.keys),a.workers)
        with data.open("x") as f:
            json.dump(payload,f,allow_nan=False,separators=(",",":"))
    if not a.capture_only:
        save(target,payload)
