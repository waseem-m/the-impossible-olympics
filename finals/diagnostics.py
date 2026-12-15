"""Validation curves, two untrained references and standard HalfCheetah-v5 transfer."""
import argparse
from multiprocessing import get_context
import numpy as np
import mujoco as mj
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from actors import actor
from arena import Race
from batch import records, dump, location
from protocol import DATA, CAMPS, SEEDS, starts, courses, check
from results import avg, table, reduce_rows, profile

EPOCHS=(0,64,128,256,384,512,768,1024)
TARGETS=("score","fixed","changed","earth","surprise","bounded","drag_s","inverted_s")
STANDARD=range(89201,89211)
OUT=DATA/"diagnostics"


def benchmark_vector(o,t):
    x=np.zeros(21,np.float32)
    x[:17]=o
    x[8:10]/=10
    x[10:17]/=20
    x[20]=(1000-t)/1000
    return x


def standard_run(policy,key):
    e=HalfCheetahEnv()
    try:
        assert e.dt==.05 and e._ctrl_cost_weight==.1
        assert not e.model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_WARMSTART)
        o,info=e.reset(seed=key)
        x0=info["x_position"]
        ret=energy=inv=0.
        for t in range(1000):
            u=policy(benchmark_vector(o,t))
            o,r,end,cut,info=e.step(u)
            assert not end and not cut and np.isfinite(o).all()
            ret+=float(r)
            energy+=.1*float(u.astype(float)@u.astype(float))
            inv+=int(np.cos(o[1])<0.)
        x=info["x_position"]-x0
        error=abs(x/e.dt-energy-ret)
        assert error<.001 and np.isfinite(ret)
        return dict(key=key,score=ret,metres=x,control_cost=energy,inverted_s=inv*e.dt,error=error)
    finally:
        e.close()


def standard(job):
    seed,camp=job
    f=OUT/f"transfer-{seed}-{camp}.csv"
    if not f.exists():
        p=actor(location("study",seed,camp)/"1024.pt")
        dump(f,[dict(seed=seed,camp=camp,**standard_run(p,k)) for k in STANDARD])
    r=records(f)
    assert [int(s["key"]) for s in r]==list(STANDARD)
    return r


def evaluate(job):
    branch,seed,camp,epoch=job
    f=OUT/f"{branch}-{seed}-{camp}-{epoch}.csv"
    if not f.exists():
        e=Race()
        rows=[]
        if camp in CAMPS:
            infer=actor(location("study",seed,camp)/f"{epoch}.pt")
        for key,a,b in starts(branch):
            for label,tape in courses(a,b):
                if camp=="Zero":
                    infer=lambda _:np.zeros(6,np.float32)
                if camp=="Uniform":
                    # One reproducible random command tape per starting pose, common to all its worlds.
                    commands=iter(np.random.default_rng([297120,key]).uniform(-1,1,(256,6)).astype(np.float32))
                    infer=lambda _:next(commands)
                # Evaluate one observation at a time, as in policy deployment.
                o,_=e.reset(seed=key,options={"tape":tape})
                count=drag=inv=0
                body=[e.model.geom(k).id for k in ("torso","head")]
                for _ in range(256):
                    u=infer(o)
                    count+=np.count_nonzero(abs(u)>=1)
                    o,r,end,_,_=e.step(u)
                    drag+=int(any(g in e.data.contact.geom for g in body))
                    inv+=int(np.cos(e.data.qpos[2])<0)
                assert end and np.isfinite(e.last[2]) and np.array_equal(e.last[0],tape)
                rows.append(dict(key=key,track=label,metres=e.last[2],bounded=count/1536,drag_s=drag*.05,inverted_s=inv*.05))
        e.close()
        dump(f,rows)
    r=records(f)
    assert len(r)==len(starts(branch))*10
    fixed,changed=[avg([v for v in r if (v["track"][0]==v["track"][1])==k],"metres") for k in (True,False)]
    earth=avg([v for v in r if v["track"]=="000"],"metres")
    surprise=avg([v for v in r if v["track"] in ("010","020","030")],"metres")
    return dict(group=branch,seed=seed,camp=camp,round=epoch,score=(fixed+changed)/2,fixed=fixed,
                changed=changed,earth=earth,surprise=surprise,**{k:avg(r,k) for k in TARGETS[-3:]})


def main(n):
    check()
    OUT.mkdir(exist_ok=True)
    with get_context("fork").Pool(n) as pool:
        refs=pool.map(evaluate,[(group,0,c,0) for group in ("grid","compare") for c in ("Zero","Uniform")])
        table("untrained",refs)
        print("Controls",refs,flush=True)
        tr=pool.map(standard,[(s,c) for s in SEEDS["study"] for c in CAMPS])
        keys=("score","metres","control_cost","inverted_s")
        blocks=reduce_rows([v for r in tr for v in r],["seed","camp"],keys)
        table("transfer_seed",blocks)
        print("Transfer",table("transfer",reduce_rows(blocks,["camp"],keys)),flush=True)
        table("transfer_spread",profile(blocks,["camp"],keys))
        estimates=pool.map(evaluate,[("grid",s,c,i) for s in SEEDS["study"] for c in CAMPS for i in EPOCHS])
        for s in SEEDS["study"]:
            assert len({r["score"] for r in estimates if r["round"]==0 and r["seed"]==s})==1
        table("validation_curve_seed",estimates)
        table("validation_curve",reduce_rows(estimates,["camp","round"],TARGETS))
        print("Validation complete",len(estimates),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-j",type=int,default=6)
    main(cli.parse_args().j)
