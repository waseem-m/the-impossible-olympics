"""Test joint position feedback around a common frozen direct-command trajectory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import fmean
import subprocess
from time import monotonic

import mujoco as mj
import numpy as np

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import contestant
from refinement.evaluation import earth_trial, records
from refinement.residual import CorrectionLane, EARTH_PARENT, combine, fit, trial
from tier1.common import save, sha, stamp, write_csv
from tier1.lane import schedule

SEEDS=(193201,193202,193203)
CHECKS=range(98521000,98521008)
DEVELOPMENT=range(98521100,98521112)
INDEPENDENT=range(98521200,98521232)
AGES=(75,150,300,500)
K_POS=1.
K_VEL=.04


class JointLane(CorrectionLane):
    """Nominal feedforward, with a PD head tracking a bounded offset target."""

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        m=self.model
        joints=m.actuator_trnid[:,0]
        self.q,self.v=m.jnt_qposadr[joints],m.jnt_dofadr[joints]
        assert np.all(m.actuator_gear[:,0]==100.)
        self.ranges=m.jnt_range[joints]
        self.reference=mj.MjData(m)
        self.commands=np.empty((self.skip,6))
        self.effort=0.
        self.limited=0
        self.target_clips=0

    def integrate(self):
        m,d=self.model,self.data
        ctrl=d.ctrl.copy()
        nominal=self.drive[self.w]*self.nominal
        offset=(ctrl-nominal)/K_POS
        pd=self.variant=="target"
        if pd:
            ref=self.reference
            mj.mj_copyData(ref,m,d)
            ref.ctrl[:]=nominal
        self.work=self.slip=0.
        for i in range(self.skip):
            action=ctrl
            if pd:
                # The original reference trajectory may already be at a joint limit.
                # Clip the commanded offset while preserving zero as a valid residual.
                q=ref.qpos[self.q]
                bounded=offset.clip(np.minimum(0.,self.ranges[:,0]-q),np.maximum(0.,self.ranges[:,1]-q))
                self.target_clips+=int(np.count_nonzero(bounded!=offset))
                action=nominal+K_POS*(q+bounded-d.qpos[self.q])+K_VEL*(ref.qvel[self.v]-d.qvel[self.v])
                self.limited+=int((np.abs(action)>1.).sum())
                action=action.clip(-1,1)
                mj.mj_step(m,ref)
            self.commands[i]=d.ctrl[:]=action
            mj.mj_step(m,d)
            self.work+=float(np.maximum(0.,d.actuator_velocity*d.actuator_force).sum())*m.opt.timestep
        self.effort=.001*float(np.square(self.commands).sum(axis=1).mean())

    def step(self,u):
        requested=combine(self.nominal,u)
        o,reward,done,trunc,info=super().step(u)
        return o,reward+.001*float(requested@requested)-self.effort,done,trunc,info


def calibration(rec):
    receipts=[]
    square=np.zeros(2)
    n=0
    for key in CHECKS:
        ref=earth_trial(contestant(rec),rec,key)
        for v in ("direct","target"):
            r=trial(rec,EARTH_PARENT,key,"earth",arm=v,factory=JointLane)
            assert all(r[q]==ref[q] for q in ("trace","commands","start","metres"))
        tape,_,_=schedule("biped",key,"earth")
        direct=JointLane(rec,EARTH_PARENT,arm="direct")
        target=JointLane(rec,EARTH_PARENT,arm="target")
        direct.reset(options=dict(key=key,tape=tape))
        target.reset(options=dict(key=key,tape=tape))
        rng=np.random.default_rng(key)
        zero=np.zeros(6,dtype="f")
        for i in range(240):
            if i%5==0:
                # Replay the same short step from a common live state, including
                # warm starts and the policy's previous requested command.
                perturb=rng.normal(0,.08,6).astype("f")
                u0=direct.nominal.copy()
                mj.mj_copyData(target.data,target.model,direct.data)
                target.t=direct.t
                target.previous[:]=direct.previous
                target.obs()
                target.step(perturb)
                # Direct replay with exactly the same perturbation, then restore
                # its reference state before advancing the next nominal step.
                scratch=target.reference
                mj.mj_copyData(scratch,direct.model,direct.data)
                t, prev=direct.t,direct.previous.copy()
                direct.step(perturb)
                square[0]+=float(np.square(direct.commands-u0).sum())
                square[1]+=float(np.square(target.commands-u0).sum())
                n+=direct.commands.size
                mj.mj_copyData(direct.data,direct.model,scratch)
                direct.t, direct.fallen = t, False
                direct.previous[:]=prev
                direct.obs()
            direct.step(zero)
            if direct.fallen:
                break
        receipts.append(dict(key=key,matched_nominal=ref["trace"],target_limited=target.limited,
                             target_excursion_clips=target.target_clips))
        direct.close()
        target.close()
    rms=np.sqrt(square/n)
    assert .80<=rms[1]/rms[0]<=1.20,rms
    return dict(baselines=receipts,simulator_control_slots_sampled=n,delivered_exploration_rms=rms.tolist())


def score(item):
    rec, name, variant, age, path, bank=item
    start=monotonic()
    act=None if path is None else actor(path)
    rows=[trial(rec,EARTH_PARENT,k,"earth",act,variant,factory=JointLane) for k in bank]
    return dict(name=name,variant=variant,age=age,rows=rows,
                checkpoint=rec["checksum"] if path is None else sha(path),seconds=monotonic()-start)


def run(workers,cutoff):
    clock=monotonic()
    out=artifacts("overnight-joint-target",expected=1<<29)
    out.mkdir()
    rec=records([EARTH_PARENT])[EARTH_PARENT]
    specs=[dict(seed=s,variant=v,parent=EARTH_PARENT,record=rec,scales=None)
           for s in SEEDS for v in ("direct","target")]
    save(out/"registration.json",dict(jobs=specs,ages=(0,*AGES),calibration=list(CHECKS),
         development=list(DEVELOPMENT),independent=list(INDEPENDENT),kp=K_POS,kd=K_VEL,
         settings="6x500 PPO, .00003, .998/.95, 150x10, std .08, clip .20",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),started=stamp(),
         design="bounded relative joint target over native 2 ms substeps plus frozen nominal feedforward"))
    save(out/"preflight.json",calibration(rec))
    folder=lambda s: out/f'{s["seed"]}-{s["variant"]}'
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(partial(fit,factory=JointLane,ages=AGES,gamma=.998),
                           [(s,folder(s),cutoff) for s in specs]))
        common=[a for a in (0,*AGES) if all((folder(s)/f"age-{a:03}/complete.json").is_file() for s in specs)]
        save(out/"sealed-tests.json",dict(age=common[-1],keys=list(INDEPENDENT)))
        for split,bank,ages in (("development",DEVELOPMENT,common),("independent",INDEPENDENT,common[-1:])):
            items=[(rec,str(s["seed"]),s["variant"],a,folder(s)/f"age-{a:03}/policy.pt",bank)
                   for s in specs for a in ages]
            items.append((rec,"frozen","direct",None,None,bank))
            raw=list(pool.map(score,items))
            save(out/f"{split}.json",raw)
            table=[]
            reference={}
            for result in raw:
                rows=result["rows"]
                for r in rows:
                    assert reference.setdefault(r["key"],r["start"])==r["start"]
                table.append(dict(name=result["name"],variant=result["variant"],age=result["age"],n=len(rows),
                    finishes=sum(r["survive"] for r in rows),metres=fmean(r["metres"] for r in rows),
                    early_metres=fmean(r["d2"] for r in rows),mid_speed=fmean(r["mid_speed"] for r in rows),
                    late_speed=fmean(r["late_speed"] for r in rows), pitch_rms=fmean(r["pitch_rms"] for r in rows),
                    work=fmean(r["work"] for r in rows),commands=sum(r["commands"] for r in rows),
                    checkpoint=result["checkpoint"],seconds=result["seconds"]))
            write_csv(out/f"{split}.csv",table)
    save(out/"complete.json",dict(fits=fits,common=common,seconds=monotonic()-clock,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
