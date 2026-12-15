"""20-second independent Live runs. See design/LIVE.md. No link to research test seeds."""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import shutil
import time

import numpy as np
import stable_baselines3 as sb
import torch as th
from stable_baselines3.common.vec_env import DummyVecEnv

from actors import actor
from batch import dump, write_json, read, records
from learning import weights, chain
from protocol import DATA, CAMPS, ROOT, digest
from race20 import Race20, N, worlds
from results import avg, table, reduce_rows
from train import nets

OUT=DATA/"endurance"
SEEDS=(101,67112,67129)
CHECKS=(512,768,1024,1280,1536,1792,2048)
SAMPLES=N*6
PRESSURE=(.25,.05,.35)


def learning_rate(remaining):
    # Exact constant first 512 rounds. SB3 calls the schedule at each rollout end.
    complete=(1.-remaining)*2048
    return .0003-.00027*max(0.,(complete-512)/1536)


def train(job):
    seed,camp,rounds=job
    folder=OUT/f"{seed}_{camp}"
    if (folder/"done.json").exists():
        assert read(folder/"done.json")["rounds"]==rounds
        return
    folder.mkdir(parents=True)
    audit=dict(poses="",first="",worlds="")
    start=time.monotonic()

    class Runners(sb.PPO):
        def train(self):
            i=self.num_timesteps//SAMPLES
            b=self.rollout_buffer
            assert b.episode_starts[0].all() and not b.episode_starts[1:].any()
            assert np.isfinite(b.returns).all()
            envs=self.env.envs
            w=np.stack([e.last[0] for e in envs])
            assert np.array_equal(w,worlds(camp,seed,i-1).T)
            for j,n in enumerate((6,0,0,0) if camp=="Blitz" else (3,1,1,1)):
                assert ((w==j).sum(0)==n).all()
            for key,x in zip(audit,(np.stack([e.last[1] for e in envs]),w[:,0],w)):
                audit[key]=chain(audit[key],x)
            np.testing.assert_allclose(b.rewards.astype(float).sum(0),[e.last[2] for e in envs],atol=2e-5)
            super().train()
            if camp=="Blitz":
                assert not any(net[0].weight[:,17:20].any() for net in nets(self.policy))
            vals=[self.logger.name_to_value["train/"+k]
                  for k in ("value_loss","policy_gradient_loss","clip_fraction","std")]
            assert np.isfinite(vals).all() and self._n_updates==i*10
            rate=self.policy.optimizer.param_groups[0]["lr"]
            assert rate==learning_rate(1.-i/rounds)
            log.writerow([i,i*SAMPLES,time.monotonic()-start,b.rewards.sum(0).mean(),
                          (abs(b.actions)>1).mean(),*vals,rate,np.count_nonzero(np.diff(w,axis=1))])
            if i in CHECKS or i in (32,64,128,256,384) or i==rounds:
                snap=self.policy.state_dict()
                th.save(snap,folder/f"{i}.pt")
                if i==512 and seed==101:
                    original=th.load(ROOT/"live/development20"/camp/"512.pt",weights_only=True)
                    assert all(th.equal(original[k],v) for k,v in snap.items()), "Live replication drift"
                print(seed,camp,i,round(rate,7),round(time.monotonic()-start,1),flush=True)

    vec=DummyVecEnv([lambda i=i:Race20(camp,seed,i) for i in range(6)])
    options=dict(n_steps=N,batch_size=120,n_epochs=10,gamma=1.,gae_lambda=.95,clip_range=.2,
                 normalize_advantage=False,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,use_sde=False,
                 target_kl=None,clip_range_vf=None,device="cpu",seed=seed)
    m=Runners("MlpPolicy",vec,learning_rate=learning_rate,**options,
              policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=th.nn.Tanh,
                                 log_std_init=-.5,optimizer_kwargs=dict(eps=1e-5)))
    with th.no_grad():
        for net in nets(m.policy):
            net[0].weight[:,17:20].zero_()
    for k,v in options.items():
        if k not in ("clip_range","device"):
            assert getattr(m,k)==v
    assert m.clip_range(1.)==.2 and m.n_envs==6
    th.save(m.policy.state_dict(),folder/"0.pt")
    write_json(folder/"config.json",dict(seed=seed,camp=camp,settings=options,
               rate="0.0003 to round 512 then linear to 0.00003 at 2048",
               rounds=rounds,init=weights(m.policy),policy=str(m.policy)))
    np.random.seed(seed+1000)
    th.manual_seed(seed+2000)
    with (folder/"metrics.csv").open("x",buffering=1) as f:
        log=csv.writer(f)
        log.writerow("round steps wall metres motor_clip vloss ploss ratio_clip std rate switches".split())
        m.learn(rounds*SAMPLES,log_interval=None)
    vec.close()
    write_json(folder/"done.json",dict(**audit,rounds=rounds,final=weights(m.policy),
               wall=time.monotonic()-start,steps=rounds*SAMPLES))


def tapes():
    for event in range(4):
        w=np.zeros(400,int)
        w[100:300]=event
        yield event,w
    yield 4,np.repeat([0,1,2,0],100)


def assess(job):
    seed,camp,rounds,mode=job
    folder=OUT/f"{seed}_{camp}"
    output=folder/f"{mode}{rounds}.csv"
    if output.exists():
        return
    policy=actor(folder/f"{rounds}.pt")
    bank=range(86101,86109) if mode=="tune" else range(86201,86221)
    rows=[]
    e=Race20(camp,seed,0)
    e.levels[1:]=1+np.diag(np.asarray(PRESSURE)-1)
    for key in bank:
        for event,w in tapes():
            o,_=e.reset(seed=key,options={"tape":w})
            inv=0
            for _ in range(N):
                u=policy(o)
                o,_,done,_,_=e.step(u)
                inv+=int(np.cos(e.data.qpos[2])<0)
            assert done and np.array_equal(w,e.last[0]) and np.isfinite(e.last[2])
            rows.append(dict(seed=seed,camp=camp,epoch=rounds,event=event,key=key,metres=e.last[2],inverted_s=inv*.05))
    e.close()
    dump(output,rows)


def main(workers):
    with get_context("fork").Pool(workers) as pool:
        for _ in pool.imap_unordered(train,[(s,c,2048) for s in SEEDS for c in CAMPS]):
            pass
        for s in SEEDS:
            reports=[read(OUT/f"{s}_{c}"/"done.json") for c in CAMPS]
            assert len({r["poses"] for r in reports})==1 and reports[1]["first"]==reports[2]["first"]
            assert len({read(OUT/f"{s}_{c}"/"config.json")["init"] for c in CAMPS})==1
        pool.map(assess,[(s,c,r,"tune") for s in SEEDS for c in CAMPS for r in CHECKS])
        raw=[row for s in SEEDS for c in CAMPS for r in CHECKS for row in records(OUT/f"{s}_{c}"/f"tune{r}.csv")]
        assert len(raw)==3*3*7*5*8
        validation=table("endurance_tune",reduce_rows(raw,["seed","camp","epoch"],["metres","inverted_s"]))
        scores=table("endurance_curve",reduce_rows(validation,["epoch"],["metres","inverted_s"]))
        best=int(min(scores,key=lambda row:(-row["metres"],int(row["epoch"])))["epoch"])
        write_json(OUT/"choice.json",dict(round=best,seed=101))
        selected=sorted({512,best})
        pool.map(assess,[(s,c,r,"review") for s in SEEDS for c in CAMPS for r in selected])
    raw=[row for s in SEEDS for c in CAMPS for r in selected for row in records(OUT/f"{s}_{c}"/f"review{r}.csv")]
    assert len(raw)==3*3*len(selected)*5*20
    table("endurance_seed",reduce_rows(raw,["seed","camp","epoch","event"],["metres","inverted_s"]))
    table("endurance",reduce_rows(raw,["camp","epoch","event"],["metres","inverted_s"]))
    report=table("endurance_overall",reduce_rows(raw,["camp","epoch"],["metres","inverted_s"]))
    print(scores,"best",best,report)
    roster=ROOT/"live"/"roster"
    roster.mkdir(exist_ok=True)
    ids={}
    for camp in CAMPS:
        source=OUT/f"101_{camp}"/f"{best}.pt"
        dest=roster/(camp+".pt")
        if not dest.exists():
            shutil.copyfile(source,dest)
        ids[camp]=digest(dest)
        assert ids[camp]==digest(source)
    write_json(roster/"cats.json",dict(seed=101,epoch=best,hashes=ids))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=6)
    main(parser.parse_args().j)
