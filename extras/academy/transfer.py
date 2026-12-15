"""Mean-policy transfer probes with new optimizers, critics and exploration."""
import argparse
import csv
import hashlib
import json
import math
from multiprocessing import get_context
from time import monotonic

import numpy as np
import torch
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv

from academy.train import Practice,BATCH,STREAMS,HOME,OUT,SLOT,sha
from academy.examine import SEEDS
from academy.exam import trial
from academy.analysis import save,estimate

SECTIONS = {"race":(0,16,32,48),"stand":(0,1,2,4,8)}
COACHES = {"race":("fresh","ramp","academy","no-up"),"stand":("fresh","direct","academy")}
RESETS = {"race":range(332100,332148),"stand":range(332202,332226)}
ACTOR = ("mlp_extractor.policy_net.","action_net.")
SCALE = .35
torch.set_num_threads(1)


def hash_parts(state,keep):
    h = hashlib.sha256()
    for name,v in sorted(state.items()):
        if keep(name):
            h.update(name.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def transplant(model,source):
    pulled = torch.load(source,weights_only=True,map_location="cpu")
    state = model.policy.state_dict()
    assert state.keys()==pulled.keys()
    is_mean = lambda k:k.startswith(ACTOR)
    nuisance = lambda k:not is_mean(k)
    fresh = hash_parts(state,nuisance)
    for k in state:
        if is_mean(k):
            state[k] = pulled[k]
    model.policy.load_state_dict(state,strict=True)
    copy = model.policy.state_dict()
    assert hash_parts(copy,nuisance)==fresh
    assert hash_parts(copy,is_mean)==hash_parts(pulled,is_mean)
    assert not model.policy.optimizer.state
    np.testing.assert_allclose(copy["log_std"].exp().numpy(),SCALE,rtol=1e-6)
    return fresh,hash_parts(copy,is_mean)


def teacher(group,seed,coach,skill,slots):
    arm = "direct" if coach=="fresh" else coach
    source = OUT/group/f"{arm}-{seed}"
    meta = json.loads((source/"setup.json").read_text())
    assert (source/"complete.json").exists() and len(meta["order"])==slots
    age = 0 if coach=="fresh" else slots//2 if skill=="race" else slots
    return source/f"{age}.pt",age


def course(folder,task,seed,coach):
    return OUT/folder/task/f"{coach}-{seed}"


def fit(job):
    group,folder,slots,rate,task,seed,coach,tiny = job
    samples = SECTIONS[task] if not tiny else (0,1)
    decision_slots = samples[-1]
    source,age = teacher(group,seed,coach,task,slots)
    dest = course(folder,task,seed,coach)
    dest.mkdir(parents=True)
    new = 790000+seed+(0 if task=="race" else 10000)
    env = DummyVecEnv([lambda i=i: Practice([task]*decision_slots,new,i,2) for i in range(STREAMS)])
    net = dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh,
               log_std_init=math.log(SCALE),optimizer_kwargs=dict(eps=1e-5))
    cfg = dict(n_steps=BATCH//STREAMS,batch_size=256,n_epochs=7,learning_rate=rate,
               gamma=.993,gae_lambda=.965,clip_range=.2,ent_coef=0.,vf_coef=.5,
               max_grad_norm=.5,normalize_advantage=False,seed=new,device="cpu",use_sde=False)
    start = monotonic()
    class Probe(sb.PPO):
        def train(self):
            k = self.num_timesteps
            self.saturation.append(float(np.mean(abs(self.rollout_buffer.actions)>1.)))
            assert np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            assert self._n_updates==k//BATCH*7
            if k%SLOT==0 and k//SLOT in samples:
                torch.save(self.policy.state_dict(),dest/f"{k//SLOT}.pt")
    model = Probe("MlpPolicy",env,policy_kwargs=net,**cfg)
    model.saturation = []
    assert model.n_envs==STREAMS and model.clip_range(1)==.2 and model.lr_schedule(0)==rate
    assert model.target_kl is None and model.clip_range_vf is None
    for k,v in cfg.items():
        if k not in ("clip_range","learning_rate","device"):
            assert getattr(model,k)==v
    baseline,policy = transplant(model,source)
    torch.save(model.policy.state_dict(),dest/"0.pt")
    # Compare raw Gaussian draws within a seed without consuming a training draw.
    initial_rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    model.learn(SLOT*decision_slots)
    assert model.num_timesteps==SLOT*decision_slots
    assert all(e.counter==SLOT*decision_slots//STREAMS for e in env.envs)
    env.close()
    meta = dict(task=task,coach=coach,seed=seed,before=age*SLOT,
        after=SLOT*decision_slots,settings=cfg,group=group,transfer=sha(source),
        mean=policy,other=baseline,stream=initial_rng,source=sha(HOME/"transfer.py"),
        seconds=round(monotonic()-start,3),saturation=float(np.mean(model.saturation)),
        spread=float(model.policy.log_std.detach().exp().mean()),tiny=tiny,
        marks={str(k):sha(dest/f"{k}.pt") for k in samples})
    with (dest/"complete.json").open("x") as f:
        json.dump(meta,f,indent=2)
    return task,seed,coach,meta["seconds"]


def exam(job):
    group,folder,slots,rate,task,seed,coach,tiny = job
    source,age = teacher(group,seed,coach,task,slots)
    dest = course(folder,task,seed,coach)
    meta = json.loads((dest/"complete.json").read_text())
    assert meta["tiny"]==tiny and meta["source"]==sha(HOME/"transfer.py")
    assert sha(source)==meta["transfer"] and meta["settings"]["learning_rate"]==rate
    keys = RESETS[task] if not tiny else range(321600,321606)
    rows = []
    for k,digest in meta["marks"].items():
        file = dest/f"{k}.pt"
        assert sha(file)==digest
        for key in keys:
            r,_,e = trial(file,task,key)
            if int(k)==0 and key==keys[0]:
                q = e.trace[:r["stop"]+1].copy()
                z,_,other = trial(source,task,key)
                assert r==z
                np.testing.assert_array_equal(q,other.trace[:z["stop"]+1])
            rows.append(dict(arm=coach,seed=seed,task=task,slot=int(k),key=key,
                             success=r["success"],prefix=r["prefix"],status=r["status"],
                             stop=r["stop"],metres=r["metres"],fall=r["fall"]))
    return meta,rows


def arguments(options):
    for seed in options.seeds:
        for t,coaches in COACHES.items():
            for a in coaches:
                yield (options.group,options.folder,options.slots,options.rate,t,seed,a,options.tiny)


def main(options):
    jobs = list(arguments(options))
    dest = OUT/options.folder
    active = []
    for job in jobs:
        _,folder,_,_,task,seed,coach,_ = job
        d = course(folder,task,seed,coach)
        if not (d/"complete.json").exists():
            if d.exists():
                raise RuntimeError(f"Archive the interrupted trial first: {d.name}")
            active.append(job)
    with get_context("fork").Pool(options.workers) as pool:
        for row in pool.imap_unordered(fit,active):
            print(*row,flush=True)
        results = list(pool.imap(exam,jobs))
    profiles,outcomes = [],[]
    for meta,values in results:
        profiles.append({k:v for k,v in meta.items() if k not in ("settings","marks")})
        outcomes.extend(values)
    for task,coaches in COACHES.items():
        for seed in options.seeds:
            row = [x for x in profiles if x["seed"]==seed and x["task"]==task]
            assert len(row)==len(coaches)
            for field in ("stream","other","after"):
                assert len(set(x[field] for x in row))==1
    save(dest/"actors.csv",profiles)
    save(dest/"results.csv",outcomes)
    if not options.tiny:
        analyze(dest,options.seeds)


def analyze(dest,seeds=SEEDS):
    with (dest/"results.csv").open() as f:
        rows = list(csv.DictReader(f))
    n = sum(len(RESETS[t])*len(c)*len(SECTIONS[t])*len(seeds) for t,c in COACHES.items())
    assert len(rows)==n
    store = {}
    for r in rows:
        tag = r["task"],r["arm"],int(r["seed"]),int(r["slot"])
        store.setdefault(tag,[]).append(r)
    comparisons = []
    for task,coaches in COACHES.items():
        def series(a,field):
            matrix = np.empty((len(seeds),len(SECTIONS[task])))
            for i,s in enumerate(seeds):
                for j,k in enumerate(SECTIONS[task]):
                    block = store[task,a,s,k]
                    assert list(map(lambda x:int(x["key"]),block))==list(RESETS[task])
                    matrix[i,j] = np.mean([int(q[field]) for q in block])
            return matrix
        for metric in (("success","prefix") if task=="race" else ("success",)):
            for a in coaches:
                baselines = [coaches[0]] if a!=coaches[0] else []
                if a=="academy":
                    baselines.append("no-up" if task=="race" else "direct")
                for b in baselines:
                    x,y = series(a,metric),series(b,metric)
                    def describe(slot,x,y):
                        comparisons.append(dict(task=task,measure=metric,arm=a,ref=b,slot=slot,
                                                value=x.mean(),baseline=y.mean(),**estimate(x-y)))
                    for j,k in enumerate(SECTIONS[task]):
                        describe(k,x[:,j],y[:,j])
                    integral = lambda z:np.trapezoid(z,x=SECTIONS[task],axis=1)/SECTIONS[task][-1]
                    describe("area",integral(x),integral(y))
    save(dest/"contrasts.csv",comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group")
    p.add_argument("folder")
    p.add_argument("--slots",type=int,required=True)
    p.add_argument("--rate",type=float,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--tiny",action="store_true")
    main(p.parse_args())
