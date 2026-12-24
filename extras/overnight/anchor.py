"""Matched frozen-parent Gaussian mean anchoring during low-rate Leap refinement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import subprocess

import numpy as np
import torch

from archive_store import artifacts
from athlete_audit.benchmark import ROOT, contestant, reader
from refinement.earth import FullLearner, TimeLimit
from tier1.common import of_state, safe_write, save, sha, stamp, versions
from tier1.lane import Lane, schedule
from tier1_improvement.evaluate import references
from tier1_improvement.fit import model_for
from tier1_improvement.earth_extensions import LEAP

SEEDS=(190461,190462)
STRENGTH=(0.,.1,.3)
BANK_KEYS=range(98551000,98551048)
AGES=(0,75,150,225,300,400,500,700,1000)
BATCH=64
N=8192


def make_bank(rec,out):
    states=[]
    began=monotonic()
    clock=0
    nominal=contestant(rec)
    for i,key in enumerate(BANK_KEYS):
        env=Lane("biped")
        tape,_,_=schedule("biped",key,"earth")
        env.reset(options=dict(key=key,tape=tape))
        sense,_=reader(rec,env,20,running=True)
        rng=np.random.default_rng(key)
        while not env.fallen and env.t<env.n:
            obs=sense()
            if env.t%6==0:
                states.append((obs.copy(),i%2))
            cmd=nominal(obs)
            if i%2 and (110 < env.t % 600 < 135):
                cmd=(cmd+rng.normal(0,.08,6)).clip(-1,1).astype("f")
            env.step(cmd)
            clock+=1
        env.close()
    rng=np.random.default_rng(98551)
    half=[]
    for tag in (0,1):
        eligible=[obs for obs,kind in states if kind==tag]
        assert len(eligible)>=N//2
        half.extend(eligible[i] for i in rng.choice(len(eligible),N//2,replace=False))
    x=torch.tensor(np.stack(half))
    parent=torch.load(ROOT/rec["path"],weights_only=True)
    with torch.no_grad():
        y=x
        for layer in ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net"):
            y=torch.nn.functional.linear(y,parent[layer+".weight"],parent[layer+".bias"])
            if layer!="action_net":
                y=y.tanh()
    path=out/"anchor-bank.pt"
    safe_write(path,lambda f:torch.save(dict(observations=x,means=y,scale=parent["log_std"].exp()),f))
    save(out/"bank.json",dict(sha256=sha(path),collected=len(states),selected=len(half),commands=clock,
                             seconds=monotonic()-began,keys=list(BANK_KEYS)))


def gradient_norm(loss, params):
    return float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in torch.autograd.grad(
        loss,params,retain_graph=True)])))


def fit(job):
    out,rec,seed,ratio,cutoff=job
    name=f"mean-{ratio:.1f}-{seed}"
    path=out/name
    path.mkdir()
    origin=dict(seed=seed,parent=rec,target_ratio=ratio,learning_rate=.000020,
                teacher=sha(out/"anchor-bank.pt"),versions=versions())
    save(path/"origin.json",origin)
    bank=torch.load(out/"anchor-bank.pt",weights_only=True)
    m=model_for(seed,.99,.95,"warm",rec,0,learner=FullLearner)
    m.body,m.arm,m.path,m.origin,m.logs="biped","T1",path,origin,[]
    m.checkpoint_ages,m.cutoff=AGES,cutoff
    m.audit=dict(poses="",worlds="",first="",falls=0,slots=0,switches=0,
                 used=[0]*4,unbroken=[0]*4,elapsed_s=0.,optimizer_s=0.)
    parent=torch.load(ROOT/rec["path"],weights_only=True)
    m.policy.log_std.data.copy_(parent["log_std"])
    m.lr_schedule=lambda _: .000020
    original=LEAP/f"seed-{seed}/age-000/policy.pt"
    # Historical release paths can move; the direct comparison also records the initial-state hash.
    init=of_state(m.policy.state_dict())
    assert init==of_state(torch.load(original,weights_only=True))
    params=tuple(m.policy.mlp_extractor.policy_net.parameters())+tuple(m.policy.action_net.parameters())
    reference=torch.tensor([-.02,.02,-.02,.02,-.02,.02],dtype=torch.float32)
    rng=np.random.default_rng([98551,seed])
    calls=0
    weight=None
    total_loss=0.

    def penalty(policy_loss):
        nonlocal weight,calls,total_loss
        idx=rng.choice(N,BATCH,replace=False)
        latent=m.policy.mlp_extractor.forward_actor(bank["observations"][idx])
        mean=m.policy.action_net(latent)
        difference=mean-bank["means"][idx]
        loss=.5*torch.square(difference/bank["scale"]).mean()
        if weight is None:
            pg=gradient_norm(policy_loss,params)
            anch=gradient_norm(.5*torch.square((difference+reference)/bank["scale"]).mean(),params)
            assert pg>0 and anch>0 and torch.abs(difference).max()<2e-6
            weight=ratio*pg/anch
            save(path/"calibration.json",dict(policy_norm=pg,reference_norm=anch,ratio=ratio,
                weight=weight,native_std=bank["scale"].tolist(),first_teacher_mae=float(difference.detach().abs().mean()),
                init_tensor_hash=init,comparison_initial_sha256=sha(original)))
        calls+=1
        total_loss+=float(loss.detach())
        return weight*loss

    m.auxiliary_actor_loss=penalty
    m.before,m.started=0.,monotonic()
    try:
        m.persist(0)
        try:
            m.learn(AGES[-1]*3000,log_interval=None,reset_num_timesteps=False)
        except TimeLimit:
            pass
        age=m.num_timesteps//3000
        assert calls==200*age
        result=dict(name=name,seed=seed,age=age,seconds=m.audit["elapsed_s"],optimizer_seconds=m.audit["optimizer_s"],
                    new_commands=m.num_timesteps,teacher_batches=calls,teacher_rows=calls*BATCH,
                    strength=weight,mean_unweighted_loss=total_loss/calls,initial=init,complete=age==AGES[-1])
        save(path/"done.json",result)
        print(stamp(),name,result,flush=True)
        return result
    finally:
        m.env.close()


def run(workers,cutoff):
    out=artifacts("overnight-anchor",expected=1<<29)
    out.mkdir()
    start=monotonic()
    rec=references()["Leap"]
    jobs=[(out,rec,seed,r,cutoff) for seed in SEEDS for r in STRENGTH]
    save(out/"registration.json",dict(jobs=[f"mean-{r:.1f}-{s}" for _,_,s,r,_ in jobs],
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),kind="anchor",
         ages=AGES,strength=STRENGTH,bank=list(BANK_KEYS),prefix="frozen native Leap, first update onward",
         teacher_calibration="repeat the same off-policy rows at fixed seed; compare gradient norms at nominal and a hypothetical .02 bias shift",
         started=stamp()))
    make_bank(rec,out)
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(fit,jobs))
    save(out/"complete.json",dict(results=results,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
