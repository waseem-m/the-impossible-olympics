"""Recover the controller inputs and motor means at the first height reading."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
from multiprocessing import get_context
import numpy as np
import torch
import mujoco as mj
from measure import spec,export
from practice import ROOT,OUT,actor,environment,sha,save
from tools.spread import preclip

DEST=OUT/"checks"/"first_command"
JS=ROOT/"player"/"means.js"
SEED=865402
PAIRS={
 "walk":("thigh_joint","leg_joint","foot_joint","thigh_left_joint","leg_left_joint","foot_left_joint"),
 "cat":("bthigh","bshin","bfoot","fthigh","fshin","ffoot")
}


def one(job):
    plan=json.loads(job.read_text())
    name=job.parent.name
    task=plan["task"]
    source=plan["source"]
    file,cfg=spec(task,source)
    assert sha(file)==plan["sha256"] and plan["cm"]==list(range(10,43))
    assert cfg.get("link") is None and cfg.get("hold",1)==1
    done=json.loads(job.with_name("done.json").read_text())
    assert sha(job.with_name("audit.csv"))==done["audit"] and sha(ROOT/"player"/"lab"/(name+".js"))==done["data"]
    with job.with_name("audit.csv").open() as f:
        checks=list(csv.DictReader(f))
    assert len(checks)==66
    env=environment(cfg)
    w=torch.load(file,weights_only=True,map_location="cpu")
    greedy=actor(file)
    x=float(checks[0]["bar"])
    start=dict(key=plan["key"],height="varied",first=.40,cue=.40,gate=0,first_x=x)
    o,_=env.reset(options=start)
    env.collect=True
    q=[env.data.qpos.copy()]
    v=[env.data.qvel.copy()]
    def snap(e,i):
        q.append(e.data.qpos.copy())
        v.append(e.data.qvel.copy())
    env.tap=snap
    while x-env.x>=3.6:
        o,r,end,_,_=env.step(greedy(o))
        assert not end
    assert env.next==0 and len(q)==env.t*env.skip+1 and not env.hits
    sig=hashlib.sha256(np.asarray(q).tobytes()+np.asarray(v).tobytes()).hexdigest()
    assert all(s["pre"]==sig and int(s["decision"])==env.t and float(s["bar"])==x for s in checks)
    m=env.model
    joints=tuple(m.joint(int(row[0])).name for row in m.actuator_trnid)
    assert joints==PAIRS[task]
    np.testing.assert_array_equal(m.actuator_ctrlrange,np.tile([-1.,1.],(6,1)))
    sigma=w["log_std"].exp().numpy()
    assert np.all(sigma>0.)
    about=dict(name=name,start=plan["key"],task=task,source=source,x=x,decision=env.t,
        reveal_s=env.t*env.dt,distance=x-env.x,sha256=sha(file),prefix=sig)
    stored=[]
    for cm in plan["cm"]:
        env.cue=cm/100.
        obs=env.obs()
        np.testing.assert_array_equal(obs[:17],o[:17])
        raw=preclip(w,obs)
        clipped=greedy(obs)
        np.testing.assert_array_equal(np.clip(raw,-1.,1.),clipped)
        if cm==40:
            np.testing.assert_array_equal(obs,o)
        stored.append(raw)
    assert len(q)==env.t*env.skip+1
    env.cue=.40
    u=greedy(o)
    env.step(u)
    np.testing.assert_array_equal(u,env.data.ctrl)
    env.close()
    mu=np.asarray(stored)
    assert mu.shape==(33,6) and np.isfinite(mu).all()
    player=dict(**about,mu=mu.tolist(),sd=sigma.tolist(),joints=joints)
    table=[]
    for cm,means in zip(plan["cm"],mu):
        for j,z in enumerate(means):
            table.append(dict(**about,reading=cm,joint=joints[j],mean=float(z),
                  command=float(np.clip(z,-1.,1.)),std=float(sigma[j])))
    return player,table


def data(a):
    if a.check:
        manifest=json.loads((a.out/"verified.json").read_text())
        assert sha(a.out/"commands.csv")==manifest["csv"] and sha(a.js)==manifest["js"]
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        assert not a.js.exists()
    jobs=sorted(p for p in (OUT/"examples").glob("*/plan.json")
        if json.loads(p.read_text()).get("first_only") and (ROOT/"player"/"lab"/(p.parent.name+".js")).is_file())
    assert len(jobs)>0
    entries={}
    table=[]
    with get_context("fork").Pool(a.j) as pool:
        for d,r in pool.imap(one,jobs):
            entries[d["name"]]=d
            table+=r
    record=dict(seed=SEED,z=np.random.default_rng(SEED).standard_normal((32,6)).tolist(),tracks=entries)
    js="window.MEANS="+json.dumps(record,separators=(",",":"),allow_nan=False)+";\n"
    if a.check:
        assert a.js.read_text()==js
        with (a.out/"commands.csv").open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in table]
    else:
        with a.js.open("x") as f:
            f.write(js)
        export(a.out/"commands.csv",table)
        save(a.out/"verified.json",dict(sets=len(entries),seed=SEED,joints=len(table),csv=sha(a.out/"commands.csv"),js=sha(a.js)))
    print("Verified",len(entries),"identical first approaches and",len(table),"motor readings.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--js",type=Path,default=JS)
    p.add_argument("-j",type=int,default=2)
    data(p.parse_args())
