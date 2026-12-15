"""Policy gradient variance on identical, freshly sampled races per frozen learner."""
import argparse
from multiprocessing import get_context
import numpy as np
import torch as th
from arena import H, Race
from learning import SIZE, advantages, weights
from protocol import DATA, SEEDS
from batch import dump, records, write_json, location, instantiate
from results import table, profile

BATCHES=32
ROUNDS=(0,128,512)


def gradients(policy,o,u,rewards,values):
    returns,_=advantages("MC",rewards,values)
    sig,_=advantages("Baseline",rewards,values)
    params=[p for n,p in policy.named_parameters() if "value_net" not in n]
    lp=policy.get_distribution(o.flatten(0,1)).log_prob(u.flatten(0,1))
    assert lp.shape==returns.flatten().shape and values.shape==returns.shape
    def grad(w,hold):
        loss=-(lp*w.detach().flatten()).mean()
        g=th.autograd.grad(loss,params,retain_graph=hold)
        return th.cat([p.flatten() for p in g]).numpy()
    return np.stack([grad(returns,True),grad(sig,False)]),float(returns.square().mean()),float(sig.square().mean())


def trace(x):
    x=np.asarray(x,np.float64)
    assert x.ndim==2 and len(x)>1 and np.isfinite(x).all()
    return float(x.var(axis=0,ddof=1).sum())


def collect(policy,envs):
    o=np.empty((H,6,21),np.float32)
    u=np.empty((H,6,6),np.float32)
    rew,val=np.zeros((2,H,6),np.float32)
    now=[e.reset()[0] for e in envs]
    with th.no_grad():
        for t in range(H):
            o[t]=now
            z,v,_=policy(th.from_numpy(o[t]))
            u[t]=z.numpy()
            val[t]=v.flatten().numpy()
            for j,(e,cmd) in enumerate(zip(envs,u[t].clip(-1,1))):
                now[j],rew[t,j],end,trunc,_=e.step(cmd)
                assert end==(t==H-1) and not trunc
    np.testing.assert_allclose(rew.astype(float).sum(0),[e.last[2] for e in envs],atol=2e-5)
    return map(th.from_numpy,(o,u,rew,val))


def assess(vectors,r2,e2):
    mc=trace(vectors[:,0])
    b=trace(vectors[:,1])
    assert mc>0
    return dict(mc=mc,baseline=b,ratio=b/mc,return_sq=np.mean(r2),value_mse=np.mean(e2),
                parameters=vectors.shape[-1],batches=len(vectors))


def evaluate(job):
    index,seed,epoch=job
    path=location("compare",seed,"Jolt","Baseline")
    policy=instantiate(path,epoch)
    start=weights(policy)
    output=DATA/"variance"/f"{seed}-{epoch}"
    output.mkdir(parents=True,exist_ok=True)
    file=output/"vectors.npz"
    if not file.exists():
        raw=[]
        envs=[Race("Jolt",90101+index,i) for i in range(6)]
        th.manual_seed(91101+index)
        for _ in range(BATCHES):
            raw.append(gradients(policy,*collect(policy,envs)))
        for e in envs:
            e.close()
        vectors,r2,e2=map(np.stack,zip(*raw))
        np.savez_compressed(file,gradients=vectors,r2=r2,e2=e2)
    else:
        with np.load(file) as data:
            vectors,r2,e2=[data[k] for k in ("gradients","r2","e2")]
    assert start==weights(policy) and vectors.shape[:2]==(BATCHES,2)
    report=dict(seed=seed,round=epoch,**assess(vectors,r2,e2))
    write_json(output/"frozen.json",dict(model=start,sim_seed=90101+index,noise_seed=91101+index,**report))
    return report


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("-j",type=int,default=5)
    with get_context("fork").Pool(a.parse_args().j) as pool:
        rows=pool.map(evaluate,[(i,s,r) for r in ROUNDS for i,s in enumerate(SEEDS["compare"])])
    table("variance_seed",rows)
    table("variance_summary",profile(rows,["round"],["mc","baseline","ratio","return_sq","value_mse"]))
    for r in ROUNDS:
        print("Round",r,"ratio",np.round([x["ratio"] for x in rows if x["round"]==r],3))
