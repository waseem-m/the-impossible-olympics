"""On-policy Gaussian PPO for the optional Live specialist experiments."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from multiprocessing import get_context
import gymnasium as gym
import mujoco
import numpy as np
import torch
import stable_baselines3 as sb
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.vec_env import DummyVecEnv
from actors import actor
from aquatics import Pool

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
SOURCES={"Walker":"roster/walker-2.pt","COM":"development20/swimCOM/512.pt",
         "Root":"development20/swimRoot/512.pt",
         **{a:"roster/"+a+".pt" for a in ("Atlas","Jolt","Blitz")}}
SHORT=tuple(range(90101,90105))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origin(name):
    if name in SOURCES:
        return ROOT/"live"/SOURCES[name]
    return ROOT/name


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def environment(cfg,seconds=20):
    if cfg["task"]=="pool":
        return Pool(cfg,seconds)
    from running import Run
    return Run(cfg,seconds)


class Hold(gym.Wrapper):
    """A motor command can span several original control periods during practice."""
    def __init__(self,env,repeat):
        super().__init__(env)
        self.repeat=repeat

    def step(self,u):
        total=0.
        for _ in range(self.repeat):
            o,r,end,truncated,info=self.env.step(u)
            total+=r
            if end or truncated:
                break
        return o,total/self.repeat,end,truncated,info


def training_env(cfg):
    e=environment(cfg)
    return Hold(e,cfg["hold"]) if cfg.get("hold",1)>1 else e


def command(policy,cfg):
    """Evaluate the same held motor command, exposing every 8 ms state."""
    period=cfg.get("hold",1)
    if period==1:
        return policy
    i=0
    previous=None
    def predict(o):
        nonlocal i,previous
        if i%period==0:
            previous=policy(o)
        i+=1
        return previous
    return predict


def episodes(cfg):
    if cfg["task"]=="physics":
        return [(90101+i,world) for i,world in enumerate(("earth","moon","ice","leg","mix"))]
    return [(k,cfg["task"]) for k in SHORT]


def small_check(file,cfg):
    policy=actor(file)
    e=environment(cfg)
    for k,world in episodes(cfg):
        action=command(policy,cfg)
        o,_=e.reset(options={"key":k,"event":world})
        total=0.
        while True:
            o,r,done,_,_=e.step(action(o))
            total+=r
            if done:
                break
        assert np.isfinite(o).all() and np.isfinite((e.x,total)).all()
        yield dict(key=k,event=world,seconds=round(e.t*e.dt,5),finish=int(not e.fallen),
                   metres=e.x,clean=getattr(e,"clean",0),hits=len(getattr(e,"hits",())),
                   lateral=getattr(e,"lateral",0.),reward=total)
    e.close()


def init(p,cfg):
    if cfg.get("init"):
        source=torch.load(origin(cfg["init"]),map_location="cpu",weights_only=True)
        target=p.state_dict()
        assert target.keys()==source.keys()
        for k,a in source.items():
            b=target[k]
            if cfg.get("expand_hidden") and a.shape!=b.shape:
                # Preserve all old hidden units. The extra units receive
                # ordinary initial incoming weights. Initially the old units
                # and final outputs ignore them, then all weights can learn.
                assert cfg["task"]=="walk" and cfg["width"]>64
                assert a.ndim==b.ndim and all(m<=n for m,n in zip(a.shape,b.shape))
                if a.ndim==1:
                    b[:len(a)]=a
                else:
                    old_rows,old_cols=a.shape
                    b[:old_rows].zero_()
                    b[:old_rows,:old_cols]=a
                    if k.endswith(".0.weight"):
                        b[:,old_cols:]=0.
            elif a.shape!=b.shape:
                assert k in ("mlp_extractor.value_net.0.weight","mlp_extractor.policy_net.0.weight")
                assert a.shape[1]<b.shape[1] and a.shape[0]==b.shape[0]
                b.zero_()
                if cfg.get("relocate_warning"):
                    assert cfg["task"]=="physics" and cfg["enrich"] and cfg["alert"]
                    assert (a.shape[1],b.shape[1])==(29,83)
                    b[:,:21]=a[:,:21]
                    b[:,-8:]=a[:,-8:]
                elif cfg.get("relocate_feet"):
                    # Existing 18 body + 15 range/height + 8 foot inputs.
                    # Insert enhanced range-by-height terms BEFORE the feet.
                    assert cfg["task"]=="walk" and cfg["enrich"] and cfg["feel"]
                    assert (a.shape[1],b.shape[1])==(41,57)
                    b[:,:33]=a[:,:33]
                    b[:,-8:]=a[:,-8:]
                else:
                    b[:,:a.shape[1]]=a
            else:
                b.copy_(a)
        p.load_state_dict(target)
        if "mean_scale" in cfg:
            with torch.no_grad():
                p.action_net.weight.mul_(cfg["mean_scale"])
                p.action_net.bias.mul_(cfg["mean_scale"])
        if "value_scale" in cfg:
            with torch.no_grad():
                # Merely change the old critic's output units.
                p.value_net.weight.mul_(cfg["value_scale"])
                p.value_net.bias.mul_(cfg["value_scale"])
    if cfg.get("std") is not None:
        with torch.no_grad():
            p.log_std.fill_(float(np.log(cfg["std"])))


def world_inputs(cfg):
    """Indices that vanish outside the named world(s) and their warnings."""
    from running import WORLDS
    assert cfg["task"]=="physics" and cfg["alert"] and cfg["enrich"]
    assert not cfg.get("disabled_warning")
    columns=set()
    for name in cfg["only_worlds"]:
        w=WORLDS.index(name)
        assert w>0
        # 18 body, 3 current world, 3 x 18 products,
        # 4 warning indicators and 4 time ramps.
        columns.update((17+w,75+w,79+w))
        n=21+(w-1)*18
        columns.update(range(n,n+18))
    assert len(columns)==21*len(cfg["only_worlds"])>0
    return tuple(sorted(columns))


def train(job,*,archive=OUT,first_only=False,stop_after=None,checkpoints=(),checkpoint_hook=None):
    name,cfg=job
    if first_only and archive.resolve()==OUT.resolve():
        raise ValueError("Use a scratch directory to reproduce one rollout")
    folder=archive/name
    if (folder/"done.json").exists():
        assert json.loads((folder/"config.json").read_text())["cfg"]==cfg
        return
    folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    rounds=cfg["rounds"]
    limit=rounds if stop_after is None else stop_after
    if not 1 <= limit <= rounds or (first_only and stop_after is not None):
        raise ValueError("Invalid fit limit")
    if any(not 0 < age <= limit for age in checkpoints):
        raise ValueError("Checkpoint is outside the fit")
    interval=cfg.get("interval",128)
    streams=cfg.get("streams",16)
    width=cfg.get("width",64)
    size=cfg.get("size",2048)
    assert size%streams==0
    args=dict(n_steps=size//streams,batch_size=cfg.get("batch",256),n_epochs=cfg.get("epochs",8),
              gamma=cfg.get("gamma",.99),learning_rate=cfg["lr"],gae_lambda=cfg.get("lam",.95),
              clip_range=cfg.get("clip",.2),ent_coef=0.,vf_coef=.5,max_grad_norm=.5,
              normalize_advantage=False,use_sde=False,target_kl=None,clip_range_vf=None,
              device="cpu",seed=cfg["seed"])
    assert size%args['batch_size']==0
    metrics=("value_loss","policy_gradient_loss","clip_fraction","std","explained_variance","approx_kl")

    class FitBudgetReached(Exception):
        """Stop after the last authorized update without compressing the schedule."""

    class Specialist(sb.PPO):
        def train(self):
            i=self.num_timesteps//size
            b=self.rollout_buffer
            assert b.full and np.isfinite(b.returns).all()
            if i==1:
                keys=("observations","actions","rewards","episode_starts","values","log_probs","advantages","returns")
                save(folder/"first.json",{k:hashlib.sha256(getattr(b,k).tobytes()).hexdigest() for k in keys})
            if first_only:
                return
            super().train()
            stats=[self.logger.name_to_value["train/"+k] for k in metrics]
            assert self._n_updates==i*self.n_epochs and np.isfinite(stats[:4]).all()
            rate=self.policy.optimizer.param_groups[0]["lr"]
            assert abs(rate-self.lr_schedule(1.-i/rounds))<1e-12
            log.writerow([i,self.num_timesteps,time.monotonic()-start,b.rewards.mean(),b.episode_starts.sum(),
                          (np.abs(b.actions)>1).mean(),rate,*stats,
                          *(np.sum([e.unwrapped.tallies for e in vec.envs],axis=0) if cfg.get("tallies") else [])])
            if i in checkpoints or i%interval==0 or i==limit:
                path=folder/f"{i}.pt"
                torch.save(self.policy.state_dict(),path)
                if checkpoint_hook is not None:
                    checkpoint_hook(i,self,folder)
            if i%interval==0 or i==limit:
                rows=list(small_check(path,cfg))
                nonlocal checks
                if checks is None:
                    checks=csv.DictWriter(checkfile,fieldnames=["round",*rows[0]])
                    checks.writeheader()
                checks.writerows(dict(round=i,**r) for r in rows)
                means=[np.mean([r[k] for r in rows]) for k in ("seconds","finish","metres","clean")]
                print(name,i,"time, finish, m, clean",np.round(means,3),"wall",round(time.monotonic()-start),flush=True)
            if i==limit and limit<rounds:
                raise FitBudgetReached

    vec=DummyVecEnv([lambda:training_env(cfg) for _ in range(streams)])
    options=args.copy()
    if "floor" in cfg:
        options["learning_rate"]=lambda rem:cfg["floor"]+rem*(cfg["lr"]-cfg["floor"])
    model=Specialist("MlpPolicy",vec,**options,policy_kwargs=dict(net_arch=dict(pi=[width]*2,vf=[width]*2),
              activation_fn=torch.nn.Tanh,log_std_init=-.5,optimizer_kwargs=dict(eps=1e-5)))
    p=model.policy
    init(p,cfg)
    frozen_inputs=0
    if cfg.get("fixed_preview"):
        assert cfg.get("range_preview") and not cfg.get("fixed_reference")
        frozen_inputs=vec.envs[0].unwrapped.before_width
    elif cfg.get("fixed_reference"):
        frozen_inputs=vec.envs[0].unwrapped.reference_width
    elif cfg.get("fixed_landing"):
        frozen_inputs=77
    elif cfg.get("fixed_flat"):
        frozen_inputs=18
    if frozen_inputs:
        # Either retain the original 18 proprioceptive coefficients or
        # retain an entire earlier actor function at the reference height.
        # Only the remaining input weights and noise scales learn in the actor.
        assert cfg["task"]=="walk" or (cfg["task"]=="cat" and cfg.get("fixed_reference"))
        assert (cfg.get("local") if frozen_inputs==18 else cfg.get("height_reference") or cfg.get("landing") or cfg.get("fixed_preview"))
        if cfg.get("fixed_landing"):
            assert vec.observation_space.shape==(99,)
        for block in (p.mlp_extractor.policy_net,p.action_net):
            block.requires_grad_(False)
        matrix=p.mlp_extractor.policy_net[0].weight
        mask=torch.ones_like(matrix)
        mask[:,:frozen_inputs]=0.
        matrix.requires_grad_(True)
        matrix.register_hook(lambda gradient:gradient*mask)
        fixed=matrix[:,:frozen_inputs].detach().clone()
    if cfg.get("only_worlds"):
        assert not frozen_inputs and vec.observation_space.shape==(83,)
        for block in (p.mlp_extractor.policy_net,p.action_net):
            block.requires_grad_(False)
        matrix=p.mlp_extractor.policy_net[0].weight
        mask=torch.zeros_like(matrix)
        mask[:,world_inputs(cfg)]=1.
        matrix.requires_grad_(True)
        matrix.register_hook(lambda gradient:gradient*mask)
        fixed=matrix[mask==0].detach().clone()
    assert model.n_envs==streams and not p.squash_output and model.device.type=="cpu"
    assert isinstance(p.action_dist,DiagGaussianDistribution) and p.log_std.requires_grad
    assert isinstance(p.optimizer,torch.optim.Adam) and p.optimizer.param_groups[0]["eps"]==1e-5
    for k,v in args.items():
        if k not in ("clip_range","learning_rate","device"):
            assert getattr(model,k)==v
    for r in (1.,.5,0.):
        assert model.clip_range(r)==args["clip_range"]
        assert abs(model.lr_schedule(r)-(cfg["lr"]*r+cfg.get("floor",cfg["lr"])*(1-r)))<1e-12
    torch.save(p.state_dict(),folder/"0.pt")
    files=["practice.py","live/pilots.py","live/actors.py","live/meet.py","core/arena.py"]
    files+=(["aquatics.py","live/models/swimmer.xml"] if cfg["task"]=="pool" else
            ["running.py","walk.py","live/models/walker2d.xml","vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml"])
    if cfg.get("starts"):
        files+=["approach_states.py",cfg["starts"]+"/states.npz",cfg["starts"]+"/manifest.json"]
    if cfg.get("landings"):
        files+=["approach_states.py","landing_states.py",cfg["landings"]+"/states.npz",cfg["landings"]+"/manifest.json"]
    meta=dict(cfg=cfg,args=args,initial=sha(folder/"0.pt"),net=str(p),optimizer=str(p.optimizer),
              source_hashes={k:sha(ROOT/k) for k in files},
              parent=sha(origin(cfg["init"])) if cfg.get("init") else None,
              torch=torch.__version__,mujoco=mujoco.__version__,sb3=sb.__version__,
              numpy=np.__version__,gym=gym.__version__,screen=episodes(cfg),steps=rounds*size)
    if stop_after is not None:
        meta.update(executed_steps=limit*size, checkpoint_ages=list(checkpoints))
    save(folder/"config.json",meta)
    start=time.monotonic()
    checks=None
    with (folder/"progress.csv").open("x",buffering=1) as f,(folder/"screen.csv").open("x",buffering=1) as checkfile:
        log=csv.writer(f)
        log.writerow(["round","steps","wall","reward","resets","saturation","learning_rate",*metrics,*(["earth","moon","ice","leg","episodes","falls","hits","clean"] if cfg.get("tallies") else [])])
        try:
            model.learn(size if first_only else rounds*size,log_interval=None)
        except FitBudgetReached:
            assert model.num_timesteps==limit*size
    if cfg.get("bar_order") and not first_only:
        from running import HEIGHT_BANDS
        totals=np.sum([e.unwrapped.exposure for e in vec.envs],axis=0)
        started,seen,periods=totals
        assert (started==started[0]).all() and (started>=seen).all() and (seen<=periods).all()
        assert int(periods.sum())<=model.num_timesteps
        completed=sum(e.unwrapped.tallies[4] for e in vec.envs)
        assert completed<=started[0]<=completed+streams
        save(folder/"bands.json",dict(bands=HEIGHT_BANDS,opened=started.tolist(),
                    seen=seen.tolist(),decisions=periods.tolist(),steps=model.num_timesteps))
    vec.close()
    if first_only:
        assert model._n_updates==0
        return
    if frozen_inputs:
        assert torch.equal(matrix[:,:frozen_inputs],fixed)
    if cfg.get("only_worlds"):
        assert torch.equal(matrix[mask==0],fixed)
    assert model.num_timesteps==limit*size and model._n_updates==limit*args["n_epochs"]
    save(folder/"done.json",dict(wall=time.monotonic()-start,steps=model.num_timesteps,
                                final=sha(folder/f"{limit}.pt")))


def batch(jobs,workers):
    if len(dict(jobs))!=len(jobs):
        raise ValueError("Repeated training directory")
    with get_context('fork').Pool(min(workers,len(jobs))) as pool:
        for _ in pool.imap_unordered(train,jobs):
            pass


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs",type=Path)
    parser.add_argument("-j",type=int,default=6)
    args=parser.parse_args()
    batch(list(json.loads(args.jobs.read_text()).items()),args.j)

