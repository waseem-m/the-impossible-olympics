"""Protected frozen-actor refinements, using continuous Gaussian PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import subprocess
from time import monotonic, time

import gymnasium as gym
import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import artifacts
from athlete_audit.benchmark import contestant, geometry_hash, reader
from tier1.common import read, safe_write, save, sha, stamp, store_state
from tier1.lane import Lane, schedule
from tier1.sprint import heat
from tier1.train import settings, snapshot
from refinement.evaluation import earth_trial, records

SEEDS=(190801,190802,190803)
AGE=(75,150,225,300)
EARTH_PARENT="length/usual0/4096"
SWITCH_PARENT="Switch"
DYNAMIC=("earth","to_moon","to_ice","to_leg")
CALIBRATION=range(98474100,98474108)
DEV=range(98474200,98474224)
INDEPENDENT=range(98474300,98474396)
LAUNCH_DEV=range(98475900,98475924)
LAUNCH_INDEPENDENT=range(98476000,98476096)


def combine(nominal, correction):
    margin=np.where(correction>=0,1.-nominal,1.+nominal)
    return (nominal+.20*margin*correction).clip(-1.,1.)


class CorrectionLane(Lane):
    def __init__(self, record, name, seed=0,lane=0,*,arm="baseline",measure=False,scales=None):
        super().__init__("biped","T1",seed,lane)
        self.parent = contestant(record)
        self.record,self.name,self.variant=record,name,arm
        self.measure,self.scales=measure,scales
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(33,),dtype=np.float32)
        self.feet={self.model.geom(n).id for n in ("foot_geom","foot_left_geom")}
        self.floor=self.model.geom("floor").id
        self.force=np.empty(6)
        self.velocity=np.empty(6)
        self.previous=np.zeros(6)
        self.totals=np.zeros(4)
        self.opened=0
        self.exposure=np.zeros(4,dtype=np.int64)

    def _new_window(self):
        self.last_disturbance=-10_000
        super()._new_window()
        if self.name==SWITCH_PARENT:
            # Exact paired allocation: two unchanged lanes, two Moon, two Ice.
            slot=(self.lane+(self.window+self.seed_id)%6)%6
            event=DYNAMIC[slot//2]
            key=98475000+6*self.window+slot+self.seed_id*10000
            self.tape,_,_=schedule("biped",key,event)

    def reset(self,*,seed=None,options=None):
        self.sense=None
        if options is not None:
            self.last_disturbance=-10_000
        self.previous.fill(0.)
        return super().reset(seed=seed,options=options)

    def obs(self):
        if self.sense is None:
            self.sense,_=reader(self.record,self,20,running=True)
        self.nominal=self.parent(self.sense())
        return np.r_[super().obs(),self.nominal,self.previous].astype("f")

    def integrate(self):
        self.work=self.slip=0.
        if not self.measure:
            return super().integrate()
        m,d=self.model,self.data
        for _ in range(self.skip):
            mj.mj_step(m,d)
            self.work+=float(np.maximum(0.,d.actuator_velocity*d.actuator_force).sum())*m.opt.timestep
            for j in range(d.ncon):
                c=d.contact[j]
                a,b=c.geom
                foot=b if a==self.floor else a if b==self.floor else -1
                if foot not in self.feet:
                    continue
                mj.mj_contactForce(m,d,j,self.force)
                if self.force[0] <= 5.:
                    continue
                mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,foot,self.velocity,0)
                y,z=(c.pos-d.geom_xpos[foot])[1:]
                vx=self.velocity[3]+self.velocity[1]*z-self.velocity[2]*y
                self.slip+=self.force[0]*abs(vx)*m.opt.timestep

    def adjust(self, u):
        return combine(self.nominal,u)

    def step(self, u):
        available=True
        if self.variant=="launch":
            available=self.t < 5*self.hz
        if self.variant=="gated":
            # Time since the actually observed intervention, never future tape values.
            available=self.w!=0 or self.t < self.last_disturbance+2*self.hz+1
        if self.w:
            self.last_disturbance=self.t
        cmd=self.adjust(u) if available else self.nominal
        self.opened+=available
        self.exposure[self.w]+=1
        self.previous[:]=self.drive[self.w]*cmd
        o,reward,end,truncated,info=super().step(cmd)
        effort=.001*float(cmd@cmd)
        self.totals+=[self.work,self.slip,effort,1]
        if self.variant=="economy":
            reward+=effort-self.scales[0]*self.work-self.scales[1]*self.slip
        return o,reward,end,truncated,info

    last_disturbance=-10_000


def trial(record,name,key,event,act=None,arm="baseline",measure=False,*,factory=CorrectionLane):
    env=factory(record,name,arm=arm,measure=measure)
    if act is None:
        def act(_):
            return np.zeros(6,dtype="f")
    physical=None

    def sample(o):
        nonlocal physical
        if physical is None:
            physical=geometry_hash(env)
        return act(o)

    try:
        row,poses,_=heat(env,sample,key,event,record=True)
        x=poses[:,0]-poses[0,0]
        cuts=[float(x[min(i*125,len(x)-1)]) for i in (2,5,15,20)]
        return dict(**row,physics=physical,work=float(env.totals[0]),loaded_slip=float(env.totals[1]),
                    old_effort=float(env.totals[2]),mid_speed=(cuts[2]-cuts[1])/10,
                    late_speed=(cuts[3]-cuts[2])/5,d2=cuts[0],
                    pitch_rms=float(np.sqrt(np.mean(poses[:,2]**2))))
    finally:
        env.close()


def calibrate(record,name):
    result=[]
    for k in CALIBRATION:
        logged=trial(record,name,k,"earth",measure=True)
        reference=earth_trial(contestant(record),record,k)
        expected=("start","trace","metres","survive","commands")
        assert all(logged[key]==reference[key] for key in expected),(name,k,logged["metres"],reference["metres"])
        result.append(logged)
    work,slip,effort=(sum(r[k] for r in result) for k in ("work","loaded_slip","old_effort"))
    assert work>0 and slip>0 and effort>0
    # Match the magnitude of the original cost on frozen trajectories.
    return (.5*effort/work,.5*effort/slip),result


class TimeLimit(Exception):
    pass


def fit(job, *, factory=CorrectionLane, ages=AGE, rate=.00003, gamma=None):
    spec,path,cutoff=job
    seed,variant,name,record,scales=(spec[k] for k in ("seed","variant","parent","record","scales"))
    path.mkdir()
    save(path/"origin.json",spec)
    begin=monotonic()
    updates=[]
    vec=DummyVecEnv([lambda i=i: factory(record,name,seed,i,arm=variant,
                                 measure=name==EARTH_PARENT,scales=scales) for i in range(6)])
    class ResidualPPO(PPO):
        def train(self):
            super().train()
            age=self.num_timesteps//3000
            updates.append(dict(age=age,seconds=monotonic()-begin,mean_reward=float(self.rollout_buffer.rewards.mean()),
                           scale=float(self.policy.log_std.exp().mean().detach()),
                           approx_kl=float(self.logger.name_to_value["train/approx_kl"])))
            stop=time()>=cutoff and age%5==0
            if age in ages or stop:
                persist(self,age)
            if stop:
                raise TimeLimit
    def persist(model,age):
        target=path/f"age-{age:03}"
        target.mkdir()
        digest=store_state(target/"policy.pt",model.policy.state_dict())
        snap=snapshot(model,age)
        snap.update(window=age//5,last_disturbance=[l.last_disturbance for l in vec.envs])
        safe_write(target/"resume.pt",lambda f:torch.save(snap,f))
        save(target/"updates.json",updates)
        updates.clear()
        save(target/"complete.json",dict(age=age,sha256=digest,resume=sha(target/"resume.pt"),
             seconds=monotonic()-begin,exposure=np.sum([e.exposure for e in vec.envs],axis=0).tolist(),
             opened=sum(e.opened for e in vec.envs)))
        print(stamp(),path.name,age,monotonic()-begin,flush=True)
    try:
        opts=settings("biped",seed)
        if gamma is not None:
            opts["gamma"]=gamma
        model=ResidualPPO("MlpPolicy",vec,learning_rate=rate,**opts,
              policy_kwargs=dict(net_arch=dict(pi=[32,32],vf=[32,32]),activation_fn=torch.nn.Tanh,
                                 log_std_init=float(np.log(.08)),optimizer_kwargs=dict(eps=1e-5)))
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        model.audit,model.origin={},spec
        persist(model,0)
        try:
            model.learn(3000*max(ages),log_interval=None)
        except TimeLimit:
            pass
        info=dict(**spec,age=model.num_timesteps//3000,seconds=monotonic()-begin)
        save(path/"done.json",info)
        return info
    finally:
        vec.close()


def run(kind,workers,cutoff):
    start=monotonic()
    out=artifacts(f"three-hour-correction-{kind}",expected=1<<28)
    out.mkdir()
    name=SWITCH_PARENT if kind=="switch" else EARTH_PARENT
    record=records([name])[name]
    if kind=="earth":
        scales,calibration=calibrate(record,name)
        save(out/"calibration.json",dict(scales=scales,rows=calibration))
        variants=("baseline","economy")
    elif kind=="launch":
        prior=artifacts("three-hour-correction-earth")
        scales=read(prior/"calibration.json")["scales"]
        variants=("launch",)
    else:
        scales=None
        variants=("ungated","gated")
        for k in CALIBRATION:
            for event in DYNAMIC:
                r=trial(record,name,k,event,arm="gated")
                ref=earth_trial(contestant(record),record,k,event=event)
                assert r["trace"]==ref["trace"] and r["start"]==ref["start"],(k,event)
    specs=[dict(seed=s,variant=v,parent=name,record=record,scales=scales) for s in SEEDS for v in variants]
    save(out/"registration.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         kind=kind,jobs=specs,ages=(0,*AGE),calibration=list(CALIBRATION),dev=list(LAUNCH_DEV if kind=="launch" else DEV),
         independent=list(LAUNCH_INDEPENDENT if kind=="launch" else INDEPENDENT),
         limit_per_job=900000,cutoff=cutoff,purpose=("speed versus motor work and loaded slip" if kind=="earth"
          else "first five seconds on Earth only, with identical existing ungated PPO control and reward"
          if kind=="launch" else "matched correction gated to observed Moon/Ice and two seconds after restoration")))
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(fit,[(s,out/f'{s["seed"]}-{s["variant"]}',cutoff) for s in specs]))
    save(out/"complete.json",dict(results=results,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("earth","switch","launch"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    o=p.parse_args()
    run(o.kind,o.workers,o.cutoff)
