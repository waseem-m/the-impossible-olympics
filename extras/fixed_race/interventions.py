"""Adapters from registered follow-ups to the existing PPO and simulator entry points."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from approach_states import state
from fixed_race.coach import LayoutPractice
from hpo import fit as fitting
from overnight.control import TimingLane
from overnight.stress import Strength
from tier1.common import sha
from tier1.obstacles import Track, courses
from tier1.refinement import Lesson
from tier1.rivals import Selector


class Geometry(LayoutPractice):
    def __init__(self,spec,lane):
        super().__init__(spec,lane)
        self.options=spec["options"]

    def reset(self,**kwargs):
        if "curriculum" in self.options:
            prefix=self.recent["whole"][-12:]
            self.randomized=len(prefix)>=8 and np.mean(prefix)>=.65
        return super().reset(**kwargs)

    def step(self,action):
        observation,reward,done,truncated,info=super().step(action)
        if "pace" in self.options and done and self.recent["whole"][-1]:
            verdict=self.space.verdict()
            if verdict["legal"]:
                reward+=.25*(1.-verdict["time"]/12.)
        return observation,reward,done,truncated,info


class RivalPractice(Lesson):
    """Both arms select from the same menu at the same approach trigger."""
    def __init__(self,job,lane):
        parent=job["parent"]
        super().__init__("biped",parent["recipe"],job["seed"],lane,"adversarial",
                         choices=courses("biped",job["menu"]),rival=None)
        self.cfg=parent["recipe"]
        self.selector=None
        if "rival" in job["options"]:
            rival=Path(job["rival"])
            assert sha(rival/"policy.pt")==job["rival_sha"]
            self.selector=Selector(rival)

    def choose(self,features):
        if self.selector is not None:
            return self.selector(features)
        return int(np.random.default_rng([3172,self.key]).integers(len(self.choices)))

    def reset(self,**kwargs):
        import gymnasium as gym
        gym.Env.reset(self,seed=kwargs.get("seed"))
        self.key=1710000000+(self.source-208000)*100000+self.lane*10000+self.episodes
        self.id=self.key
        self.episodes+=1
        self.actions=[]
        self.prefix=[]
        self.order=0
        self.pending=True
        return self.space.begin(self.key,self.choices[0]),{}

    def step(self,action):
        self.actions.append(action.copy())
        result=super().step(action)
        if result[2]:
            self.finished.clear()
        return result

    def commit(self):
        self.rival=self.choose
        super().commit()
        self.rival=None

    def __getstate__(self):
        return {k:v for k,v in vars(self).items() if k!="space"}

    def __setstate__(self,packet):
        vars(self).update(packet)
        self.space=Track("biped",self.cfg)
        if hasattr(self,"actions"):
            # Rebuild the approach with the original plan, then perform the same
            # recorded selection at the same boundary before applying later actions.
            original=list(self.actions)
            self.space.begin(self.key,self.choices[0])
            committed=not self.pending
            for j,action in enumerate(original):
                self.space.advance(action)
                if committed and self.space.entry is not None:
                    if self.order:
                        self.space.begin(self.key,self.choices[self.order])
                        for u in original[:j+1]:
                            self.space.advance(u)
                    committed=False


class RandomPhysics(Strength,TimingLane):
    def __init__(self,job,lane):
        super().__init__(job["parent"],"Switch",job["seed"],lane,arm="uniform")

    def _new_window(self):
        super()._new_window()
        rng=np.random.default_rng([173881,self.seed_id,self.lane,self.window])
        self.levels(tuple(rng.uniform(lo,hi) for lo,hi in ((.25,.65),(.05,.40),(.35,.75))))


def environment(job,lane):
    if job.get("native_running") or job.get("native_cat_hurdles"):
        from .distill_transfer import CatHurdles, Runner
        env=Runner(job,lane) if job.get("native_running") else CatHurdles(job,lane)
    elif job["family"]=="switch":
        env=RandomPhysics(job,lane) if "random-physics" in job["options"] else TimingLane(
            job["parent"],"Switch",job["seed"],lane,arm="uniform")
    elif job.get("rival"):
        env=RivalPractice(job,lane)
    else:
        env=Geometry(dict(parent=job["parent"],seed=job["seed"],arm="whole",
                     arm_name="randomized" if job.get("randomized") else "familiar",
                     options=job["options"]),lane)
    return fitting.Counted(env)


def fit(path,end,cutoff,pause):
    job=fitting.read(path/"job.json")
    create=fitting.create
    physics=fitting.physics_state

    def unwrap(env):
        if job.get("native_cat_hurdles"):
            return state(env.env.track.e)
        return state(env.env.space.e) if isinstance(env.env,RivalPractice) else physics(env)

    def build(spec):
        model=create(spec)
        if job.get("initial"):
            initial=job["initial"]
            assert sha(initial["path"])==initial["checksum"]
            start=torch.load(initial["path"],weights_only=False,map_location="cpu")
            model.policy.load_state_dict(start.get("policy",start),strict=True)
        if job.get("teacher"):
            # Reuse the earlier-policy KL in the exact stock PPO loss. In both
            # arms the entropy slot carries -coefficient*KL, with no entropy bonus.
            from teacher.proximal import forward_kl
            from athlete_audit.benchmark import ROOT
            teacher=job["teacher"]
            if teacher.get("packet"):
                source=ROOT/teacher["path"]
                assert sha(source)==teacher["checksum"]
                packet=torch.load(source,weights_only=False,map_location="cpu")
                guide=packet.get("policy",packet)
            else:
                guide=fitting.checkpoint_actor_source(teacher)
            evaluate=model.policy.evaluate_actions
            scale=job.get("kl",.5 if "self-distill" in job["options"] else 0.)
            schedule=job.get("kl_decay")
            model.ent_coef=1.
            def scored(obs,actions):
                value,log_prob,_=evaluate(obs,actions)
                policy=model.policy
                kl=forward_kl(guide,policy.action_dist.distribution.loc,obs,policy.log_std)
                weight=scale
                if schedule:
                    start,end,floor=schedule
                    fraction=min(1.,max(0.,(model.num_timesteps-start)/(end-start)))
                    weight*=1-fraction*(1-floor)
                return value,log_prob,-weight*kl
            model.policy.evaluate_actions=scored
        return model

    with patch.object(fitting,"make_environment",environment),patch.object(fitting,"create",build), \
         patch.object(fitting,"physics_state",unwrap):
        fitting.fit(path,end,cutoff,pause)
