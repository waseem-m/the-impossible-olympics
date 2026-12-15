"""What action perturbation would the simulated motors actually receive?"""
import argparse
from collections import defaultdict
import csv
import hashlib
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import json
import torch
import numpy as np
from practice import actor,OUT,ROOT,environment,sha,save
from measure import export
from tools.matching import pairs
from ledger import designs

KEYS=tuple(range(90131,90139))
SEED=639174
REPS=128


def preclip(weights,o):
    y=torch.from_numpy(o[None])
    for i,key in enumerate(("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")):
        y=torch.nn.functional.linear(y,weights[key+".weight"],weights[key+".bias"])
        if i<2:
            y=y.tanh()
    return y[0].numpy()


def draws(mu,eps,spread,drive):
    expected=np.clip(mu,-1.,1.)
    raw=mu+eps*spread
    commands=np.clip(raw,-1.,1.)
    changed=commands-expected
    effective=changed*drive
    assert np.max(np.abs(effective)-np.abs(eps*spread))<=1.e-12
    return dict(raw2=np.mean((eps*spread)**2),command2=np.mean(changed**2),
                motor2=np.mean(effective**2),saturated=np.mean(abs(raw)>1.),
                tiny_delta=np.mean(abs(effective)<.001))


def block(args):
    a,b,key,plan=args
    cfg=plan[a]
    wide,low=OUT/a/"0.pt",OUT/b/"0.pt"
    assert cfg["std"]>plan[b]["std"]>0.
    high,small=[torch.load(p,weights_only=True,map_location="cpu") for p in (wide,low)]
    assert {k for k in high if not torch.equal(high[k],small[k])}=={"log_std"}
    assert cfg.get("hold",1)==1 and cfg.get("link") is None
    sigmas={name:w["log_std"].exp().numpy().astype(float) for name,w in ((a,high),(b,small))}
    for name,sigma in sigmas.items():
        np.testing.assert_allclose(sigma,plan[name]["std"],rtol=1.e-6)
    e=environment(cfg)
    task=cfg["task"]
    event=cfg.get("course",task)
    o,_=e.reset(options=dict(key=key,event=event,height="high"))
    greedy,other=actor(wide),actor(low)
    rng=np.random.default_rng([SEED,key,cfg["seed"]])
    seen=hashlib.sha256()
    values={a:[],b:[]}
    while True:
        u=greedy(o)
        if e.t%10==0:
            np.testing.assert_array_equal(other(o),u)
            mean_action=preclip(high,o)
            np.testing.assert_array_equal(mean_action.clip(-1.,1.),u)
            seen.update(o.tobytes())
            seen.update(mean_action.tobytes())
            eps=rng.standard_normal((REPS,len(u)))
            drive=np.ones_like(u,dtype=float)
            if e.w==3:
                drive[3:]=e.motor
            for name in (a,b):
                values[name].append(draws(mean_action.astype(float),eps,sigmas[name],drive))
        o,_,done,_,_=e.step(u)
        if done:
            break
    e.close()
    for name,obs in values.items():
        assert obs
        values[name]=dict(trial=name,event=event,key=key,seed=cfg["seed"],states=len(obs),
                          samples=len(obs)*REPS*len(u),sigma=plan[name]["std"],means_sha=seen.hexdigest(),
                          **{k:float(np.mean([z[k] for z in obs])) for k in obs[0]})
    return list(values.values())


def summarize(records,plan,preview):
    for name in dict.fromkeys(r["trial"] for r in records):
        group=[r for r in records if r["trial"]==name]
        cfg=plan[name]
        assert len(group)==(2 if preview else len(KEYS))
        samples=sum(r["samples"] for r in group)
        avg=lambda k:sum(r[k]*r["samples"] for r in group)/samples
        row=dict(trial=name,event=group[0]["event"],seed=cfg["seed"],n=len(group),samples=samples,
                 initial=cfg["std"],raw_rms=np.sqrt(avg("raw2")),action_rms=np.sqrt(avg("command2")),
                 motor_rms=np.sqrt(avg("motor2")),saturation=avg("saturated"),small=avg("tiny_delta"))
        if not preview:
            p=OUT/name
            assert (p/"done.json").exists()
            with (p/"progress.csv").open() as f:
                log=list(csv.DictReader(f))
            last=OUT/name/f"{cfg['rounds']}.pt"
            final=torch.load(last,weights_only=True,map_location="cpu")
            assert np.isclose(float(final["log_std"].exp().mean()),float(log[-1]["std"]),rtol=1.e-6)
            row.update(sigma_end=log[-1]["std"],contact=log[-1]["hits"],
                       during_sat=mean(float(r["saturation"]) for r in log),
                       clip_rate=mean(float(r["clip_fraction"]) for r in log),
                       episodes=log[-1]["episodes"],falls=log[-1]["falls"],final=sha(last))
        yield row


def run(dest,workers,preview):
    cases=[(a,b) for a,b,diff in pairs() if diff==["std"]]
    assert len(cases)==6
    if preview:
        cases=[(a,b) for a,b in cases if "bar" in a][:1]
    cfg=dict(designs())
    jobs=[(a,b,key,{a:cfg[a],b:cfg[b]}) for a,b in cases for key in (KEYS[:2] if preview else KEYS)]
    with get_context("fork").Pool(workers) as pool:
        samples=[r for rr in pool.imap(block,jobs,chunksize=1) for r in rr]
    dest.mkdir(exist_ok=False,parents=True)
    export(dest/"starts.csv",samples)
    export(dest/"initial.csv",list(summarize(samples,cfg,preview)))
    save(dest/"done.json",dict(preview=preview,seed=SEED,repetitions=REPS,
                               files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("-j",type=int,default=2)
    opt=p.parse_args()
    run(opt.out or OUT/"checks"/("spread_preview" if opt.preview else "spread"),opt.j,opt.preview)
