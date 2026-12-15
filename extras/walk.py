"""Development walkers. Independent from race training and race starts."""
from pathlib import Path
import argparse
import csv
import json
import time
from multiprocessing import get_context

import mujoco as mj
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch as th

from actors import actor
from pilots import Trial, reset_key
from protocol import ROOT, DATA, digest
from learning import weights

BASE = DATA/"walk"
REF = ROOT/"live"/"reference"
CENTRE=np.array([1.2]+[0.]*17,dtype=np.float32)
SCALE=np.array([.15,.4]+[.65]*6+[3,1.5,3]+[6]*6+[1],dtype=np.float32)
SHORT=tuple(range(82001,82006))
VALID=tuple(range(82101,82131))
TEST=tuple(range(83001,83101))


class Walk(Trial):
    def __init__(self, scaled=False, survival=1.):
        super().__init__("walker2d",survival=survival)
        self.limit=2500
        self.scaled=scaled

    def obs(self):
        o=super().obs()
        return (o-CENTRE)/SCALE if self.scaled else o


def environment(cfg):
    if "bonus" in cfg:
        from steps import Stride
        return Stride(cfg)
    if "reward_scale" in cfg:
        from windows import Window
        return Window(cfg)
    return Walk(cfg.get("scaled",False),cfg.get("survival",1.))


class FootSensor:
    """Recompute post-step pose and normal forces without perturbing the simulator."""
    def __init__(self, model):
        self.model=model
        self.aux=mj.MjData(model)
        self.weight=model.body_mass.sum()*abs(model.opt.gravity[2])
        self.right,self.left=[model.geom(k).id for k in ("foot_geom","foot_left_geom")]
        self.force=np.empty(6)
        self.jac=np.empty((3,model.nv))

    def read(self,d,slip=False):
        m,q=self.model,self.aux
        q.qpos[:]=d.qpos
        q.qvel[:]=d.qvel
        q.ctrl[:]=d.ctrl
        mj.mj_forward(m,q)
        rf=lf=0.
        speed=[]
        for j in range(q.ncon):
            c=q.contact[j]
            first,second=c.geom
            if first!=0 and second!=0:
                continue
            foot=second if first==0 else first
            if foot!=self.right and foot!=self.left:
                continue
            mj.mj_contactForce(m,q,j,self.force)
            if foot==self.right:
                rf+=self.force[0]
            else:
                lf+=self.force[0]
            if slip and self.force[0]>=.1*self.weight:
                mj.mj_jac(m,q,self.jac,None,c.pos,int(m.geom_bodyid[foot]))
                speed.append(abs(self.jac[0]@q.qvel))
        return q.geom_xpos[self.right,0]-q.geom_xpos[self.left,0],rf/self.weight,lf/self.weight,speed


def count(sequence):
    return np.count_nonzero(np.diff(sequence[sequence!=0]))


def summarize(trace, begin=0):
    g,rf,lf=trace.T
    leader=((g>=.10)&(rf>=.10)&(lf<.10)).astype(int)-((g<=-.10)&(lf>=.10)&(rf<.10)).astype(int)
    # Additional check of persistent, unambiguous loading for 4 successive samples.
    sums=np.convolve(leader,np.ones(4),mode="valid") if len(g)>=4 else np.zeros(1)
    return dict(changes=count(leader),late=count(leader[1875:]),sustained=count(sums[abs(sums)==4]),
                lead_right=np.mean(g>0),onefoot=np.mean((rf>=.1)^(lf>=.1)),
                right_bw=rf.mean(),left_bw=lf.mean())


def trial(policy,cfg,key,detail=False,*,custom_env=None):
    env=environment(cfg) if custom_env is None else custom_env
    o,_=env.reset(seed=reset_key("walker2d",key))
    sensor=FootSensor(env.model)
    trace=[]
    score,clip,total=0.,0,0.
    slips=[]
    while True:
        u=policy(o)
        before=env.x
        o,r,end,_,_=env.step(u)
        if env.t<=1000:
            score+=(env.x-before)/env.dt+float(not env.fallen)-.001*float(u@u)
        clip+=np.count_nonzero(abs(u)>=1)
        total+=r
        g,rf,lf,speed=sensor.read(env.data,detail)
        slips.extend(speed)
        trace.append((g,rf,lf))
        if end:
            break
    finish=int(not env.fallen and env.t==2500)
    gait=summarize(np.array(trace))
    goal=finish and env.x>=50 and gait["changes"]>=20 and gait["late"]>=4
    assert np.isfinite([total,env.x,score]).all()
    row=dict(key=key,seconds=env.t*env.dt,metres=env.x,finish=finish,goal=int(goal),
             score8=score,return20=total,clip=clip/(6*env.t),**gait,
             slip=np.median(slips) if slips else None)
    env.close()
    return row


def config(seed,scaled,lr,rounds=1536,**extra):
    return dict(seed=seed,scaled=scaled,lr=lr,rounds=rounds,**extra)


def first():
    # Fixed IDs for the archived trial folders (1=0.0001, 2=0.0003).
    return [(f"scale/{s}_{int(scale)}_{trial_id}",config(s,scale,rate))
            for s in (63022,63081) for scale in (False,True) for trial_id,rate in ((2,.0003),(1,.0001))]


def effective_rate(cfg,iteration):
    """Optional linear taper. Constant-rate trial configurations remain unchanged."""
    if "taper" not in cfg or iteration<=cfg["taper"]:
        return cfg["lr"]
    ratio=min(1.,(iteration-cfg["taper"])/(cfg["rounds"]-cfg["taper"]))
    return cfg["lr"]*(1.-ratio)+cfg["floor"]*ratio


def train_walk(job):
    name,cfg=job
    folder=BASE/name
    if (folder/"done.json").exists():
        assert json.loads((folder/"config.json").read_text())["cfg"]==cfg
        return
    folder.mkdir(parents=True)
    streams=cfg.get("streams",8)
    assert streams in (4,8)
    args=dict(n_steps=2048//streams,batch_size=128,n_epochs=cfg.get("epochs",10),gamma=cfg.get("gamma",.99),
              learning_rate=cfg["lr"],gae_lambda=cfg.get("lam",.95),clip_range=cfg.get("width",.2),
              ent_coef=0.,vf_coef=.5,max_grad_norm=.5,normalize_advantage=False,use_sde=False,
              target_kl=None,clip_range_vf=None,device="cpu",seed=cfg["seed"])
    rounds=cfg["rounds"]
    interval=cfg.get("interval",64)

    class WalkerPPO(sb.PPO):
        def train(self):
            i=self.num_timesteps//2048
            b=self.rollout_buffer
            assert b.full and np.isfinite(b.returns).all()
            if i == 1 and cfg.get("audit_fork", False):
                # Compare every input to the first PPO update across paired continuations.
                import hashlib
                keys = ("observations", "actions", "rewards", "episode_starts",
                        "values", "log_probs", "advantages", "returns")
                hashes = {k: hashlib.sha256(getattr(b, k).tobytes()).hexdigest() for k in keys}
                (folder / "rollout.json").write_text(json.dumps(hashes, indent=2))
            super().train()
            assert self.policy.optimizer.param_groups[0]["lr"]==effective_rate(cfg,i)
            stats=[self.logger.name_to_value["train/"+s] for s in
                   ("value_loss","policy_gradient_loss","clip_fraction","std","explained_variance")]
            assert np.isfinite(stats[:4]).all() and self._n_updates==i*self.n_epochs
            metric.writerow([i,self.num_timesteps,time.monotonic()-start,b.rewards.mean(),
                             b.episode_starts.sum(),(np.abs(b.actions)>1).mean(),*stats])
            if i%interval==0 or i==rounds:
                output=folder/f"{i}.pt"
                th.save(self.policy.state_dict(),output)
                policy=actor(output)
                rows=[trial(policy,cfg,key) for key in SHORT]
                nonlocal val
                if val is None:
                    val=csv.DictWriter(fvalid,fieldnames=["round",*rows[0]])
                    val.writeheader()
                val.writerows(dict(round=i,**r) for r in rows)
                info=[np.mean([r[k] for r in rows]) for k in ("finish","goal","metres","changes","sustained")]
                print(name,i,"finish, joint, metres, changes, sustained",np.round(info,2),
                      "wall",round(time.monotonic()-start),flush=True)

    vec=DummyVecEnv([lambda:environment(cfg) for _ in range(streams)])
    options=dict(args)
    if "taper" in cfg:
        options["learning_rate"]=lambda remaining:effective_rate(cfg,round(rounds*(1.-remaining)))
    model=WalkerPPO("MlpPolicy",vec,**options,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),
              activation_fn=th.nn.Tanh,log_std_init=-.5,optimizer_kwargs=dict(eps=1e-5)))
    if "init" in cfg:
        source=ROOT/cfg["init"]
        model.policy.load_state_dict(th.load(source,weights_only=True))
    assert model.n_envs==streams and model.n_steps*streams==2048 and not model.policy.squash_output
    assert model.lr_schedule(0.)==effective_rate(cfg,rounds)
    for k,v in args.items():
        if k not in ("clip_range","learning_rate","device"):
            assert getattr(model,k)==v
    assert model.lr_schedule(1.)==cfg["lr"] and model.clip_range(1.)==args["clip_range"]
    meta=dict(cfg=cfg,args=args,init=weights(model.policy),net=str(model.policy),
              optimizer=str(model.policy.optimizer),torch=th.__version__,mujoco=mj.__version__,
              sb3=sb.__version__,xml=digest(ROOT/"live/models/walker2d.xml"),keys=SHORT)
    (folder/"config.json").write_text(json.dumps(meta,indent=2))
    th.save(model.policy.state_dict(),folder/"0.pt")
    start=time.monotonic()
    val=None
    with (folder/"monitor.csv").open("x",buffering=1) as f,(folder/"check.csv").open("x",buffering=1) as fvalid:
        metric=csv.writer(f)
        metric.writerow("round steps wall reward resets saturation v_loss p_loss ratio_clip std ev".split())
        model.learn(rounds*2048,log_interval=None)
    vec.close()
    (folder/"done.json").write_text(json.dumps(dict(wall=time.monotonic()-start,steps=model.num_timesteps,
                                                    final=weights(model.policy))))


def execute(jobs,workers):
    with get_context("fork").Pool(min(len(jobs),workers)) as pool:
        for _ in pool.imap_unordered(train_walk,jobs):
            pass


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j',type=int,default=8,help='Concurrent single-thread runs')
    execute(first(),p.parse_args().j)
