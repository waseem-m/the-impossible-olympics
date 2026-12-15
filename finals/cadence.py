"""Secondary one-step actor-critic test with fresh two-decision chunks."""
import argparse
import csv
import json
import time
from multiprocessing import get_context

import torch as th
import numpy as np

from arena import H, schedule
from protocol import DATA, SEEDS, GRIDS, check
from learning import build, weights, full_losses, chain
from batch import write_json, read, score, validate_job, location, dump
from results import table,avg,profile,reduce_rows

CHUNK=2
ROUNDS=H//CHUNK
LR=[rate for rate,_ in GRIDS["TD"]]


def signals(rewards,values,bootstrap):
    """One-step residuals. The final state of a nonterminal chunk still has value."""
    with th.no_grad():
        targets=rewards+th.cat((values[1:],bootstrap[None]),0)
        return targets-values,targets


def update(policy,rows,obs,done):
    ob=th.cat([r[0] for r in rows])
    raw=th.cat([r[1] for r in rows])
    v=th.stack([r[2].flatten() for r in rows])
    rewards=th.from_numpy(np.stack([r[3] for r in rows]))
    with th.no_grad():
        next_v=th.zeros_like(v[0]) if done else policy.predict_values(th.from_numpy(obs)).flatten()
    signal,target=signals(rewards,v,next_v)
    a,loss,lp=full_losses(policy,ob,raw,signal,target)
    eps=(lp.detach()-th.cat([r[4] for r in rows])).abs().max().item()
    assert np.isfinite(eps)
    policy.optimizer.zero_grad()
    (a+.5*loss).backward()
    norm=th.nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
    policy.optimizer.step()
    return float(a.detach()),float(loss.detach()),float(norm),eps


def train(path,seed,rate,rounds):
    if (path/"done.json").exists():
        assert read(path/"done.json")["rounds"]==rounds and read(path/"config.json")["rate"]==rate
        return
    path.mkdir(parents=True)
    m=build("Jolt",seed,"TD",rate,None)
    net,vec=m.policy,m.env
    cfg=dict(m.config,batch_size=CHUNK*6,n_steps=CHUNK,method="TD-short",
             updates=ROUNDS,collector="fresh two-decision batches")
    write_json(path/"config.json",cfg)
    # Retain the exact sampler construction for cross-validation with common inference.
    write_json(path/"network.json",m.config)
    th.save(net.state_dict(),path/"0.pt")
    np.random.seed(seed+1000)
    th.manual_seed(seed+2000)
    obs=vec.reset()
    audit=dict(poses="",initial_worlds="",worlds="")
    start=time.monotonic()
    cpu=time.process_time()
    with (path/"metrics.csv").open("x",buffering=1) as f:
        log=csv.writer(f)
        log.writerow(("round steps optimizer wall cpu metres saturation std actor critic norm lp_err changes").split())
        for i in range(1,rounds+1):
            ret=np.zeros(6)
            sat=[]
            losses=[]
            for first in range(0,H,CHUNK):
                rows=[]
                for t in range(first,first+CHUNK):
                    x=th.from_numpy(obs)
                    with th.no_grad():
                        z,v,lp=net(x)
                    obs,r,done,_=vec.step(z.clamp(-1,1).numpy())
                    assert np.all(done==(t==H-1))
                    sat.append(np.mean(abs(z.numpy())>1.))
                    rows.append((x,z,v,r,lp))
                    ret+=r
                    if i==1 and first==0 and t==0:
                        np.savez(path/"first.npz",obs=x.numpy(),z=z.numpy(),v=v.numpy(),lp=lp.numpy())
                losses.append(update(net,rows,obs,done.all()))
            worlds=np.stack([e.last[0] for e in vec.envs])
            assert np.array_equal(worlds,schedule("Jolt",seed,i-1).T)
            assert np.all(np.sort(worlds,0).T==[0,0,0,1,2,3])
            poses=np.stack([e.last[1] for e in vec.envs])
            for k,x in zip(audit,(poses,worlds[:,0],worlds)):
                audit[k]=chain(audit[k],x)
            np.testing.assert_allclose(ret,[e.last[2] for e in vec.envs],atol=2e-5,rtol=2e-6)
            assert net.optimizer.state[net.log_std]["step"].item()==ROUNDS*i
            loss=np.array(losses)
            assert np.isfinite(loss).all()
            log.writerow([i,i*1536,i*ROUNDS,time.monotonic()-start,time.process_time()-cpu,ret.mean(),
                          np.mean(sat),net.log_std.detach().exp().mean().item(),*loss[:,:3].mean(0),
                          loss[:,3].max(),np.count_nonzero(np.diff(worlds,axis=1))])
            if i in (64,128,256,384,512,rounds):
                th.save(net.state_dict(),path/f"{i}.pt")
    write_json(path/"done.json",dict(rounds=rounds,wall=time.monotonic()-start,
                cpu=time.process_time()-cpu,final=weights(net),**audit))
    vec.close()


def one(trial):
    path,seed,rate,rounds=trial
    print("start",path,flush=True)
    train(*trial)
    g="compare" if rounds==512 else "screen"
    orig=location(g,seed,"Jolt","TD",None if g=="compare" else 0)
    for k in ("poses","initial_worlds","worlds"):
        assert read(path/"done.json")[k]==read(orig/"done.json")[k]
    assert read(path/"config.json")["init"]==read(orig/"config.json")["init"]
    first=np.load(path/"first.npz")
    ref=np.load(orig/"sample.npz")
    for k in ("obs","z","v","lp"):
        np.testing.assert_array_equal(first[k][0].squeeze(),ref[k][0].squeeze())
    validate_job((path,g,[rounds] if g=="screen" else [0,64,128,256,384,512]))
    print("done",path,flush=True)
    return dict(seed=seed,rate=rate,**score(path,rounds),wall=read(path/"done.json")["wall"],
                cpu=read(path/"done.json")["cpu"])


def main(workers):
    check()
    base=DATA/"cadence"
    with get_context("fork").Pool(workers) as pool:
        screen=pool.map(one,[(base/"screen"/f"td{i}"/str(seed),seed,rate,256)
                             for seed in SEEDS["screen"] for i,rate in enumerate(LR)])
        table("cadence_grid",screen)
        rank=[]
        for rate in LR:
            vals=[r["score"] for r in screen if r["rate"]==rate]
            rank.append((-float(np.mean(vals)),float(np.std(vals)),rate))
        _,_,best=min(rank)
        write_json(base/"choice.json",dict(rate=best))
        print("choice",best,flush=True)
        rows=pool.map(one,[(base/"compare"/str(s),s,best,512) for s in SEEDS["compare"]])
    for r in rows:
        for method in ("TD","PPO"):
            old=location("compare",r["seed"],"Jolt",method)
            r["vs_"+method]=r["score"]-score(old,512)["score"]
    table("cadence_seed",rows)
    table("cadence_summary",profile(rows,[],list(rows[0])[2:]))
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=5)
    main(p.parse_args().j)
