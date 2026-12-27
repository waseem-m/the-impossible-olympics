"""PPO worker with policy/optimizer/RNG and simulator recovery at rollout boundaries."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import random
from time import monotonic, time
from unittest.mock import patch

import cloudpickle
from correction import provenance
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

from academy.train import Practice as Academy, schedule as timetable
from approach_states import state
from athlete_audit.benchmark import ROOT
from hpo.design import digest, milestones, rate
from overnight.control import TimingLane
from overnight.hurdle_access import Practice as Hurdle, replay
from tier1.common import of_state, read, safe_write, save, sha
from tier1.lane import Lane

ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.", "log_std")


def checkpoint_actor_source(record):
    """Read a flat policy or an unnormalized inference snapshot."""
    path=Path(record["weights"]) if record.get("weights") else ROOT/record["path"]
    if sha(path)!=record["checksum"]:
        raise ValueError(f"Policy checksum mismatch: {path}")
    checkpoint=torch.load(path,weights_only=True,map_location="cpu")
    if "policy" in checkpoint:
        if checkpoint.get("moments") is not None:
            raise ValueError(f"Native training requires an unnormalized policy: {path}")
        return checkpoint["policy"]
    return checkpoint


class WholeHurdle(Hurdle):
    def __getstate__(self):
        # Track contains a hashlib instance. Reconstruct it from the unfinished episode.
        return {k:v for k,v in vars(self).items() if k!="space"}

    def __setstate__(self, data):
        from tier1.obstacles import Track
        vars(self).update(data)
        self.space = Track("biped",self.spec["parent"]["recipe"])
        if hasattr(self, "active"):
            replay(self.space,self.key,self.panel,self.active)


class Counted(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.laws = np.zeros(4,dtype=np.int64)
        self.episodes = 0
        self.commands = 0

    def step(self, action):
        e = self.env
        if isinstance(e,Lane):
            self.laws[e.w] += 1
        obs, reward, done, cut, info = e.step(action)
        self.commands += 1
        self.episodes += done or cut
        return obs,reward,done,cut,info


class Proprioception(VecEnvWrapper):
    """Running-only observation scaling. No statistics from scoring enter this object."""
    def __init__(self, venv):
        super().__init__(venv)
        self.stats = RunningMeanStd(shape=(17,))

    def transform(self, obs):
        return normalized_obs(obs, (self.stats.mean,self.stats.var))

    def reset(self):
        obs = self.venv.reset()
        self.stats.update(obs[:,:17])
        return self.transform(obs)

    def step_wait(self):
        obs,r,d,info = self.venv.step_wait()
        self.stats.update(obs[:,:17])
        for i in info:
            if "terminal_observation" in i:
                i["terminal_observation"] = self.transform(i["terminal_observation"])
        return self.transform(obs),r,d,info


def normalized_obs(obs, moments):
    if moments is None:
        return obs
    mean, variance = moments
    a = obs.copy()
    a[..., :17] = np.clip((a[..., :17]-mean)/np.sqrt(variance+1e-8),-10.,10.)
    return a


def make_environment(job, i):
    f, method, seed, parent = (job[k] for k in ("family","method","seed","parent"))
    if f == "running":
        env = Lane("biped",method,seed,i)
    elif f == "switch":
        env = TimingLane(parent,"Switch",seed,i,arm="uniform")
    elif f == "hurdle":
        # Original 384-slot timetable continues with ordinary races at larger budgets.
        env = Academy(timetable(method,384,seed)+["race"]*384,seed,i,2)
    else:
        env = WholeHurdle(dict(parent=parent,seed=seed,arm="whole"),i,{})
    return Counted(env)


def underlying(vec):
    return vec.venv if isinstance(vec,Proprioception) else vec


def physics_state(env):
    e = env.env
    # Workers launched with -m may pickle WholeHurdle from __main__ by value.
    # The imported base class retains its identity when old packets are loaded.
    return state(e.space.e if isinstance(e, Hurdle) else e)


def packet(model):
    vec=model.env
    envs=underlying(vec).envs
    return dict(semantics=provenance.semantics(),lanes=cloudpickle.dumps(envs),physics=[physics_state(e) for e in envs],
        policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict(),
        random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        obs=model._last_obs.copy(), starts=model._last_episode_starts.copy(),
        age=model.num_timesteps, updates=model._n_updates,
        stats=deepcopy(vec.stats) if isinstance(vec,Proprioception) else None)


def restore(model, data):
    vec=model.env
    provenance.packet_ok(data)
    envs=cloudpickle.loads(data["lanes"])
    for e in underlying(vec).envs:
        e.close()
    underlying(vec).envs=envs
    for e, expected in zip(envs,data["physics"],strict=True):
        np.testing.assert_array_equal(physics_state(e),expected)
    if isinstance(vec,Proprioception):
        vec.stats=data["stats"]
    # Reconstruct the first observation using current native sensors.
    obs=[]
    for wrapper in envs:
        lane=wrapper.env
        if hasattr(lane,"space") and hasattr(lane.space,"sensor"):
            x=lane.space.sensor.obs()
        else:
            x=lane.obs()
        obs.append(x)
    fresh=np.stack(obs)
    if isinstance(vec,Proprioception):
        fresh=vec.transform(fresh)
    provenance.validate_obs(data["obs"],fresh)
    model.policy.load_state_dict(data["policy"])
    model.policy.optimizer.load_state_dict(data["optimizer"])
    model.num_timesteps=data["age"]
    model._n_updates=data["updates"]
    model._last_obs=fresh.copy()
    model._last_episode_starts=data["starts"].copy()
    random.setstate(data["random"])
    np.random.set_state(data["numpy"])
    torch.set_rng_state(data["torch"])


class Pause(Exception):
    pass


class Worker(PPO):
    def train(self):
        start=monotonic()
        seen=[]
        clip_fn=torch.nn.utils.clip_grad_norm_

        def norm(parameters, cap):
            if not seen:
                p=self.policy
                def gradnorm(parameters):
                    norms=[t.grad.detach().norm() for t in parameters if t.grad is not None]
                    return float(torch.stack(norms).norm()) if norms else 0.
                seen.append([gradnorm(list(p.mlp_extractor.policy_net.parameters())+
                                      list(p.action_net.parameters())+[p.log_std]),
                             gradnorm(list(p.mlp_extractor.value_net.parameters())+
                                      list(p.value_net.parameters()))])
            return clip_fn(parameters,cap)

        if not np.isfinite(self.rollout_buffer.returns).all():
            raise ArithmeticError("Nonfinite returns")
        with torch.no_grad():
            sample=torch.as_tensor(self.rollout_buffer.observations[:32,0],dtype=torch.float32)
            mean=self.policy.get_distribution(sample).distribution.mean.numpy().clip(-1,1)
            actions=self.rollout_buffer.actions[:32,0].clip(-1,1)
            delta=actions-mean
            if self.delivery_family=="switch":
                nominal=sample[:,21:27].numpy()
                def command(x):
                    return nominal+.20*np.where(x>=0,1.-nominal,1.+nominal)*x
                delta=command(actions)-command(mean)
        with patch.object(torch.nn.utils,"clip_grad_norm_",norm):
            super().train()
        kl=float(self.logger.name_to_value["train/approx_kl"])
        value=float(self.logger.name_to_value["train/value_loss"])
        if not math.isfinite(kl) or not math.isfinite(value):
            raise ArithmeticError("Nonfinite optimizer metrics")
        self.audit(dict(age=self.num_timesteps,kl=kl,value=value,grad=seen[0],
                        delivered_exploration_rms=float(np.sqrt(np.square(delta).mean())),
                        optimizer_seconds=monotonic()-start,
                        clipped_ratio=float(self.logger.name_to_value["train/clip_fraction"]),
                        action_clip=float((np.abs(self.rollout_buffer.actions)>1).mean()),
                        raw_sigma=float(self.policy.log_std.detach().exp().mean())))


def create(job):
    f,cfg,seed=job["family"],job["cfg"],job["seed"]
    vec=DummyVecEnv([lambda i=i: make_environment(job,i) for i in range(cfg["lanes"])])
    if cfg["obs_norm"]:
        vec=Proprioception(vec)
    settings=dict(n_steps=cfg["steps"],batch_size=cfg["batch"],n_epochs=cfg["epochs"],gamma=cfg["gamma"],
                  gae_lambda=cfg["lam"],clip_range=cfg["clip"],normalize_advantage=cfg["normalize"],
                  ent_coef=cfg["entropy"],vf_coef=cfg["vf"],max_grad_norm=cfg["grad"],seed=seed,device="cpu",
                  use_sde=False,clip_range_vf=None,target_kl=None)
    net=dict(net_arch=dict(pi=[cfg["actor"]]*2,vf=[cfg["critic"]]*2),
             activation_fn=torch.nn.Tanh if cfg["activation"]=="tanh" else torch.nn.ReLU,
             log_std_init=math.log((cfg["std"] or .5)*cfg["noise"]),optimizer_kwargs=dict(eps=1e-5))
    m=Worker("MlpPolicy",vec,learning_rate=rate(f,cfg,0),policy_kwargs=net,**settings)
    m.delivery_family=f
    m.lr_schedule=lambda _:rate(f,cfg,m.num_timesteps)
    p=m.policy
    if f=="hurdle" and cfg["critic"]!=64 and cfg["actor"]==64:
        base=Worker("MlpPolicy",vec,learning_rate=rate(f,cfg,0),policy_kwargs=dict(
            net,net_arch=dict(pi=[64]*2,vf=[64]*2)),**settings)
        p.load_state_dict({k:v for k,v in base.policy.state_dict().items()
                           if k.startswith(ACTOR_PREFIXES)},strict=False)
    with torch.no_grad():
        if f=="switch":
            p.action_net.weight.zero_()
            p.action_net.bias.zero_()
        if f=="running":
            for net_ in (p.mlp_extractor.policy_net,p.mlp_extractor.value_net):
                net_[0].weight[:,18:21].zero_()
        if f=="wide":
            tensors=checkpoint_actor_source(job["parent"])
            tensors={k:v for k,v in tensors.items() if k.startswith(ACTOR_PREFIXES)}
            result=p.load_state_dict(tensors,strict=False)
            assert not result.unexpected_keys and all(not x.startswith(ACTOR_PREFIXES) for x in result.missing_keys)
            p.log_std.add_(math.log(cfg["noise"]))
    for k,v in settings.items():
        if k not in ("device","clip_range"):
            assert getattr(m,k)==v,k
    assert m.clip_range(1.)==cfg["clip"] and not p.squash_output
    random.seed(seed+301)
    np.random.seed(seed+302)
    torch.manual_seed(seed+303)
    return m


def latest(path):
    found=[]
    for receipt in path.glob("state-*.json"):
        d=read(receipt)
        file=receipt.with_suffix(".pt")
        if file.is_file() and sha(file)==d["sha"]:
            found.append((d["age"],file))
    return max(found,default=(0,None))


def fit(path, end, cutoff, pause):
    torch.set_num_threads(1)
    job=read(path/"job.json")
    cfg=job["cfg"]
    stride=cfg["lanes"]*cfg["steps"]
    assert end%stride==0
    m=create(job)
    age, source=latest(path)
    if source:
        provenance.packet_ok(read(source.with_suffix(".json")))
        archived=torch.load(source,weights_only=False,map_location="cpu")
        assert archived["job_sha"]==digest(job)
        restore(m,archived)
        if job["family"] == "wide":
            print(f"Restored Wide at {age} decisions from {source.name}", flush=True)
    def publish_policy(steps, data):
        weights=path/f"policy-{steps}.pt"
        if weights.with_suffix(".json").is_file():
            return
        safe_write(weights,lambda f:torch.save(dict(policy=data["policy"],
            moments=None if data["stats"] is None else (data["stats"].mean,data["stats"].var)),f),replace=True)
        save(weights.with_suffix(".json"),dict(age=steps,sha=sha(weights),
            exposure=sum((e.laws for e in underlying(m.env).envs),start=np.zeros(4,np.int64)).tolist(),
            commands=sum(e.commands for e in underlying(m.env).envs)))
    if age>=end:
        if age==end and source:
            publish_policy(age,archived)
        m.env.close()
        return
    if not (path/"init.json").exists():
        save(path/"init.json",dict(actor=of_state({k:v for k,v in m.policy.state_dict().items()
                                                 if k.startswith(ACTOR_PREFIXES)})))
    began=monotonic()
    last_save=began
    marks=set(milestones(job["family"],end))
    history=[]
    def persist(steps, keep):
        nonlocal last_save
        data=packet(m)
        data["job_sha"]=digest(job)
        slots=sorted(path.glob("state-rolling-*.json"),key=lambda x:read(x)["age"])
        rolling=0 if not slots else 1-int(slots[-1].stem[-1])
        token=f"state-{steps}" if keep else f"state-rolling-{rolling}"
        recovery=path/(token+".pt")
        safe_write(recovery,lambda f:torch.save(data,f),replace=recovery.exists())
        save(recovery.with_suffix(".json"),dict(age=steps,sha=sha(recovery),semantics=provenance.semantics()),replace=True)
        if keep:
            publish_policy(steps,data)
        log=path/"updates.jsonl"
        import json
        with log.open("a") as f:
            for item in history:
                f.write(json.dumps(item,allow_nan=False)+"\n")
        history.clear()
        last_save=monotonic()
        part=dict(age=steps,increment=steps-age,seconds=last_save-began,
                  packet_bytes=recovery.stat().st_size,started_age=age)
        save(path/"progress.json",part,replace=True)
        # Each new durable state closes a disjoint cost interval. Preserve the whole history.
        save(path/"segments"/f"{steps}.json",part,replace=True)
        import os
        if os.environ.get("V2_HEARTBEAT"):
            Path(os.environ["V2_HEARTBEAT"]).touch()

    def audit(row):
        history.append(row)
        steps=row["age"]
        import os
        stop=(time()>=cutoff or pause.exists() or
              bool(os.getenv('V2_PAUSE') and Path(os.environ['V2_PAUSE']).exists()))
        if steps in marks or stop or monotonic()-last_save>=90:
            persist(steps,steps in marks)
        if stop and steps<end:
            raise Pause

    m.audit=audit
    try:
        m.learn(end-age,reset_num_timesteps=False,log_interval=None)
    except Pause:
        pass
    finally:
        m.env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("end",type=int)
    p.add_argument("cutoff",type=float)
    p.add_argument("pause",type=Path)
    a=p.parse_args()
    fit(a.path,a.end,a.cutoff,a.pause)
