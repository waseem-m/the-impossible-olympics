"""Test more attempts at transitions using genuine replayed approach/landing states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
import subprocess
from time import monotonic, time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import artifacts, workspace
from approach_states import state
from athlete_audit.benchmark import ROOT, contestant, geometry_hash
from refinement.evaluation import check_physics, records, summarize
from tier1.common import read, of_state, safe_write, save, sha, stamp, write_csv
from tier1.obstacles import BARS, PANEL, Track, ordinary
from tier1_improvement.hurdle_gae import judge

SEEDS = (193611, 193612)
ARMS = ("whole", "mixed", "competence")
PARENT = "horizon/wideShort/384"
ARCHIVE = workspace()/"extras/results"
DONORS = ("Spring", "horizon/wide/1536")
AGES = (0, 128, 384, 768, 1536)
BANK = range(98561000, 98561072)
DEV = range(98561100, 98561112)
TEST = range(98561200, 98561224)
STRIDE = 4096


def replay(track, key, panel, actions):
    track.begin(key, ordinary("biped",key,panel))
    for action in actions:
        assert not track.e.stop
        track.advance(action)
    assert not track.e.stop


def collect(key, rec, cfg):
    panel = PANEL[(key//6)%len(PANEL)]
    donor = Track("biped",rec["recipe"])
    clone = Track("biped",cfg)
    donor.begin(key,ordinary("biped",key,panel))
    physics = geometry_hash(donor.e)
    commands = []
    rows = {}
    act = contestant(rec)
    checked = replayed = 0
    try:
        while not donor.e.stop and len(commands)<950 and len(rows)<2:
            cmd = act(donor.o)
            donor.advance(cmd)
            commands.append(cmd)
            if donor.e.stop:
                break
            choice = None
            if "approach" not in rows and donor.e.x>=donor.plan[0][0]-3.6:
                if donor.e.x<=donor.plan[0][0]-3.4:
                    choice = "approach"
            if "landing" not in rows and donor.sensor.next==1:
                choice = "landing"
            if choice is None:
                continue
            clone.begin(key,ordinary("biped",key,panel))
            assert clone.initial==donor.initial and geometry_hash(clone.e)==physics
            for u in commands:
                clone.advance(u)
            assert not clone.e.stop
            np.testing.assert_array_equal(state(clone.e),state(donor.e))
            orig = Track("biped",cfg)
            replay(orig,key,panel,commands)
            replayed+=2*len(commands)
            # One branch came through a different sensor, then receives equal commands.
            for _ in range(8):
                u = act(donor.o)
                clone.advance(u)
                orig.advance(u)
                checked+=2
                np.testing.assert_array_equal(state(clone.e),state(orig.e))
                np.testing.assert_array_equal(clone.o,orig.o)
                if clone.e.stop:
                    assert clone.verdict()==orig.verdict()
                    break
            if hasattr(orig.e,"close"):
                orig.e.close()
            rows[choice] = dict(key=key,panel=panel,donor=rec["name"],commands=np.array(commands),
                                position=donor.e.x,clock=donor.e.t,start=donor.initial,physics=physics,
                                state=state(donor.e),next_gate=donor.sensor.next)
        if not donor.e.stop:
            # Certify the landing candidate subsequently passed under the donor;
            # the student's next states, actions and outcomes are always its own.
            while not donor.e.stop:
                u=act(donor.o)
                donor.advance(u)
            grade=donor.verdict()
            if grade["prefix"]<1:
                rows.pop("landing",None)
        elif donor.verdict()["prefix"]<1:
            rows.pop("landing",None)
        return rows,donor.e.t+replayed,checked
    finally:
        for t in (clone,donor):
            if hasattr(t.e,"close"):
                t.e.close()


class Practice(gym.Env):
    def __init__(self, spec, lane, bank):
        self.spec, self.lane, self.bank = spec,lane,bank
        self.space = Track("biped",spec["parent"]["recipe"])
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(413,),dtype=np.float32)
        self.action_space = gym.spaces.Box(-1,1,(6,),dtype=np.float32)
        self.starts = dict(whole=0,approach=0,landing=0)
        self.commands = dict(whole=0,approach=0,landing=0)
        self.recent = {label:[] for label in self.commands}
        self.episode = self.replayed = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode+=1
        rng=np.random.default_rng([98561,self.spec["seed"],self.lane,self.episode])
        mode="whole"
        keep=(self.commands["whole"]-self.commands["approach"]-self.commands["landing"])>=1500
        if self.spec["arm"]!="whole" and keep and rng.random()<.30:
            if self.spec["arm"]=="mixed":
                mode=("approach","landing")[int(rng.integers(2))]
            else:
                # Approach first. Unlock landing exposure after legal first-bar competence;
                # a sufficiently poor rolling first-bar result reverts to approach work.
                recent=self.recent["whole"][-12:]
                mode="landing" if len(recent)>=8 and fmean(recent)>=.65 else "approach"
        self.mode=mode
        if mode=="whole":
            key=130_000_000 + (self.spec["seed"]-SEEDS[0])*2_000_000 + 8*self.episode+self.lane
            self.key,self.panel=key,PANEL[int(rng.integers(len(PANEL)))]
            self.active=[]
            self.space.begin(key,ordinary("biped",key,self.panel))
        else:
            item=self.bank[mode][int(rng.integers(len(self.bank[mode])))]
            self.key,self.panel=item["key"],item["panel"]
            self.active=list(item["commands"])
            replay(self.space,self.key,self.panel,self.active)
            self.replayed+=len(self.active)
            np.testing.assert_array_equal(state(self.space.e),item["state"])
            assert self.space.sensor.next==item["next_gate"]
        self.starts[mode]+=1
        return self.space.o,{}

    def step(self,u):
        self.commands[self.mode]+=1
        self.active.append(u.copy())
        o=self.space.advance(u)
        if not self.space.e.stop:
            return o,0.,False,False,{}
        grade=self.space.verdict()
        recent=self.recent[self.mode]
        recent.append(int(grade["prefix"]>=1))
        del recent[:-12]
        return o,grade["legal"]+grade["prefix"]/BARS["biped"],True,False,{}

    def health(self):
        return dict(starts=self.starts,commands=self.commands,replayed=self.replayed,
                    episode=self.episode,recent=self.recent)

    def recovery(self):
        return dict(**self.health(),key=self.key,panel=self.panel,mode=self.mode,actions=self.active,
                    physical_state=state(self.space.e),observation=self.space.o)


class Cutoff(Exception):
    pass


def fit(job, *, ages=AGES):
    out,spec,bank,cutoff=job
    name=f'{spec["seed"]}-{spec["arm"]}'
    path=out/name
    path.mkdir(exist_ok=True)
    from finish_line.data import freeze
    freeze(path/"origin.json",spec)
    clock=monotonic()
    optimizer_time=0.
    data=[]
    vec=DummyVecEnv([lambda i=i: Practice(spec,i,bank) for i in range(8)])
    m=None

    def rate(_):
        age=m.num_timesteps/STRIDE if m else 0.
        return 9e-6+51e-6*max(0.,1-age/1536)

    class Student(PPO):
        def train(self):
            nonlocal optimizer_time
            started=monotonic()
            super().train()
            optimizer_time+=monotonic()-started
            age=self.num_timesteps//STRIDE
            data.append(dict(age=age,seconds=monotonic()-clock,optimizer_s=optimizer_time,
                             fit_reward=float(self.rollout_buffer.rewards.mean()),
                             clip=float(self.logger.name_to_value["train/clip_fraction"])))
            stop=time()>=cutoff
            if age in ages or stop:
                persist(age)
            if stop and age<ages[-1]:
                raise Cutoff

    def persist(age):
        target=path/f"age-{age:04}"
        if (target/"complete.json").exists():
            check_state=torch.load(target/"policy.pt",weights_only=True)
            assert all(torch.equal(v,check_state[k]) for k,v in m.policy.state_dict().items())
            return
        if target.exists():
            import uuid
            target.rename(target.with_name(target.name+"-partial-"+uuid.uuid4().hex))
        target.mkdir()
        safe_write(target/"policy.pt",lambda file:torch.save(m.policy.state_dict(),file))
        if age:
            # The in-flight Track hashers are reconstructed by replaying the saved active prefix.
            # Keep it explicit so restore can cross-check physics and observations before use.
            import random
            np_state=np.random.get_state()
            safe_write(target/"recovery.pt",lambda file:torch.save(
                dict(policy=m.policy.state_dict(),optimizer=m.policy.optimizer.state_dict(),
                     environments=[e.recovery() for e in vec.envs],torch_rng=torch.get_rng_state(),
                     numpy_rng=np_state,python_rng=random.getstate(),obs=m._last_obs,
                     episode_starts=m._last_episode_starts,decisions=m.num_timesteps,updates=m._n_updates),file))
        save(target/"complete.json",dict(age=age,checkpoint=sha(target/"policy.pt"),
                    resume=sha(target/"recovery.pt") if age else None,lanes=[e.health() for e in vec.envs],
                    init=of_state(m.policy.state_dict()) if age==0 else None))
        print(stamp(),name,age,monotonic()-clock,flush=True)

    width=spec["parent"]["recipe"]["width"]
    m=Student("MlpPolicy",vec,n_steps=512,batch_size=512,n_epochs=7,gamma=.998,gae_lambda=.95,
              clip_range=.18,normalize_advantage=False,ent_coef=0.,max_grad_norm=.5,vf_coef=.5,
              learning_rate=rate,device="cpu",seed=spec["seed"],
              policy_kwargs=dict(net_arch=dict(pi=[width]*2,vf=[width]*2),activation_fn=torch.nn.Tanh,
                                 optimizer_kwargs=dict(eps=1e-5)))
    p=ROOT/spec["parent"]["path"]
    assert sha(p)==spec["parent"]["checksum"]
    m.policy.load_state_dict(torch.load(p,weights_only=True),strict=True)
    with torch.no_grad():
        m.policy.value_net.weight.zero_()
        m.policy.value_net.bias.zero_()
    try:
        persist(0)
        try:
            from correction.continuity import learn
            def resume_clock(elapsed,spent):
                nonlocal clock,optimizer_time
                clock-=elapsed
                optimizer_time=spent
            learn(m,ages[-1]*STRIDE,path,data,resume_clock)
        except Cutoff:
            pass
        save(path/"updates.json",data)
        counts={k:sum(e.commands[k] for e in vec.envs) for k in vec.envs[0].commands}
        assert sum(counts.values())==m.num_timesteps and counts["whole"]*2>=m.num_timesteps
        result=dict(name=name,age=m.num_timesteps//STRIDE,commands=m.num_timesteps,targets=counts,
                    replay_cost=sum(e.replayed for e in vec.envs),seconds=monotonic()-clock,
                    optimizer_s=optimizer_time)
        save(path/"done.json",result)
        return result
    finally:
        vec.close()


def score(job):
    name,age,path,rec,keys=job
    start = monotonic()
    rows=[judge(path,rec["recipe"],key,panel) for key in keys for panel in PANEL]
    return dict(name=name,age=age,sha256=sha(path),rows=rows,seconds=monotonic()-start)


def run(workers,cutoff):
    out=artifacts("overnight-hurdle-access-v4",expected=1<<30)
    out.mkdir()
    began=monotonic()
    registry=records(DONORS)
    archive_parent=ARCHIVE/(PARENT+".pt")
    provenance=read(archive_parent.parent/"config.json")
    parent=registry[PARENT]=dict(name=PARENT, path=str(archive_parent), recipe=provenance["cfg"],
                                 schema="legacy",body="biped",view="",checksum=sha(archive_parent))
    specs=[dict(seed=s,arm=a,parent=parent) for s in SEEDS for a in ARMS]
    save(out/"registration.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        bank=list(BANK),development=list(DEV),independent=list(TEST),ages=AGES,jobs=specs,panels=PANEL,
        donors={n:registry[n] for n in DONORS},donor_commands_are_warm_state_only=True,
        method="70% whole reset target, at least half of agent decisions from whole starts; full-race exams",
        natural_legal_terminal_reward=True,settings="8x512 PPO, .998/.95, 512x7, clip .18, .000060→.000009",
        started=stamp()))
    bank=dict(approach=[],landing=[])
    physical=checks=0
    for j,key in enumerate(BANK):
        found,n,checked=collect(key,registry[DONORS[j//36]],parent["recipe"])
        physical+=n
        checks+=checked
        for mode,row in found.items():
            bank[mode].append(row)
    assert min(map(len,bank.values()))>=8
    safe_write(out/"bank.pt",lambda f:torch.save(bank,f))
    save(out/"bank.json",dict(counts={k:len(v) for k,v in bank.items()},
                            verification_commands=checks,collection_and_replay_commands=physical,sha256=sha(out/"bank.pt")))
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(fit,[(out,s,bank,cutoff) for s in specs]))
        ages=[a for a in AGES if all((out/f"{f['name']}/age-{a:04}/complete.json").is_file() for f in fits)]
        save(out/"sealed-tests.json",dict(age=ages[-1],keys=list(TEST)))
        for split,keys,grid in (("development",DEV,ages),("independent",TEST,ages[-1:])):
            jobs=[(f["name"],a,out/f"{f['name']}/age-{a:04}/policy.pt",parent,keys) for f in fits for a in grid]
            jobs.extend((n,None,ROOT/r["path"],r,keys) for n,r in registry.items())
            raw=list(pool.map(score,jobs))
            check_physics(raw)
            save(out/f"{split}.json",raw)
            table=[]
            for group in raw:
                item=dict(name=group["name"],age=group["age"],sha256=group["sha256"])
                for panel in (*PANEL,"pooled"):
                    selected=[r for r in group["rows"] if panel=="pooled" or r["panel"]==panel]
                    table.append(dict(**summarize(item,"B",split,selected,"fixed"),panel=panel))
            write_csv(out/f"{split}.csv",table)
    save(out/"complete.json",dict(fits=fits,ages=ages,seconds=monotonic()-began,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
