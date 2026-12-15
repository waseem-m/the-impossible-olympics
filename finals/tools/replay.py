"""Rebuild a study race from XML and actor weights, with no training or scoring imports.

Default: the first start in DATA.md, including all natural races and swaps.
--all: every original, replication and crossed-panel record. No files written.
"""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch
from torch.nn.functional import linear

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/"evidence"
XML=ROOT/"vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml"
STATE=mj.mjtState.mjSTATE_INTEGRATION
CAMP={"A":"Atlas","J":"Jolt","B":"Blitz"}
PHYSICAL=np.array([[1,1,1],[.4,1,1],[1,.25,1],[1,1,.35]])
if not __debug__:
    raise RuntimeError("Assertions must be active.")
torch.set_num_threads(1)


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def digest(array):
    return sha256(array.tobytes(order="C")).hexdigest()


def actor(weights):
    # These are only the three actor layers. No critic or sampling at deployment.
    state=torch.load(weights,map_location="cpu",weights_only=True)
    layers=[(state[k+".weight"],state[k+".bias"]) for k in
            ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")]
    assert [tuple(w.shape) for w,_ in layers]==[(64,21),(64,64),(6,64)]
    def command(obs):
        x=torch.from_numpy(obs).view(1,21)
        x=torch.tanh(linear(x,*layers[0]))
        x=torch.tanh(linear(x,*layers[1]))
        return linear(x,*layers[2]).clamp(-1,1)[0].numpy()
    return command


class Runner:
    def __init__(self):
        self.model=m=mj.MjModel.from_xml_path(str(XML))
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_WARMSTART)
        self.data=mj.MjData(m)
        assert (m.nq,m.nv,m.nu,m.opt.timestep)==(9,9,6,.01)
        assert [m.actuator(i).name for i in range(3)]==["bthigh","bshin","bfoot"]
        self.gravity=float(m.opt.gravity[2])
        self.friction=m.geom_friction[:,0].copy()
        self.states=np.empty((257,mj.mj_stateSize(m,STATE)))
        self.actions=np.empty((256,6),dtype=np.float32)

    def world(self,code):
        g,f,p=PHYSICAL[code]
        self.model.opt.gravity[2]=self.gravity*g
        self.model.geom_friction[:,0]=self.friction*f

    def simulate(self,start,donor,recipient,a,tape,*,contacts=None):
        m,d=self.model,self.data
        self.world(tape[0])
        mj.mj_resetData(m,d)
        rng=np.random.default_rng(start)
        d.qpos[:]+=rng.uniform(-.1,.1,9)
        d.qvel[:]+=.1*rng.standard_normal(9)
        mj.mj_forward(m,d)
        mj.mj_getState(m,d,self.states[0],STATE)
        obs=np.empty(21,dtype=np.float32)
        if contacts is not None:
            head,body=m.geom("head").id,m.geom("torso").id
        for t,code in enumerate(tape):
            if t and code!=tape[t-1]:
                self.world(code)
            # Cast to 32 bits before scaling, exactly as when collecting observations.
            obs[:8]=d.qpos[1:]
            obs[8:17]=d.qvel
            obs[8:10]/=10
            obs[10:17]/=20
            obs[17:20]=PHYSICAL[code]-1
            obs[20]=(256-t)/256
            self.actions[t]=(donor if t<a else recipient)(obs)
            d.ctrl[:]=self.actions[t]
            d.ctrl[:3]*=PHYSICAL[code,2]
            mj.mj_step(m,d,nstep=5)
            mj.mj_getState(m,d,self.states[t+1],STATE)
            if contacts is not None:
                touches=d.contact.geom
                contacts[t]=head in touches or body in touches
        assert abs(d.time-12.8)<1e-9


def compare(runner,r,base,a,b):
    q,u=runner.states,runner.actions
    assert digest(q[base:])==r["trajectory"],("trajectory",r)
    assert digest(u[base:])==r["commands"],("commands",r)
    x=q[:,1]-q[base,1]
    for k,v in zip(["initial","end_change","post","finish","recovery"],
                   [x[a+40],x[b],x[b+40],x[-1],x[b+40]-x[b]]):
        assert abs(float(r[k])-v)<1e-10,(k,v,r)
    return x[-1]


@torch.no_grad()
def check(job):
    cohort,seed,group,bank,example=job
    pair_only=group!="study"
    base={"study":E/"analysis","replication":E/"replication/analysis","cross":E/"banks"}[group]/str(seed)
    races=csv_rows(base/"races.csv")
    swaps=csv_rows(base/"forks.csv")
    policies={}
    ids={}
    tags="AJ" if pair_only else "BAJ"
    for tag in tags:
        weights=E/cohort/"PPO"/(str(seed)+"_"+CAMP[tag])/"1024.pt"
        ids[tag]=sha256(weights.read_bytes()).hexdigest()
        policies[tag]=actor(weights)
    runner=Runner()
    counts=Counter()
    with np.load(base/"snapshots.npz",allow_pickle=False) as stored:
        for start,begin,end in bank:
            if example and start!=bank[0][0]:
                continue
            finish={}
            forks={}
            for r in races:
                if int(r["start"])!=start:
                    continue
                track=r["track"]
                tag=r["camp"]
                assert int(r["seed"])==seed and r["weights"]==ids[tag]
                if len(track)==3:
                    left,middle,right=map(int,track)
                    assert left==right
                    a,b=begin,end
                    tape=[left]*a+[middle]*(b-a)+[right]*(256-b)
                else:
                    assert not pair_only and len(track)==4
                    tape=[int(c) for c in track for _ in range(64)]
                    a,b=64,192
                assert (a,b)==(int(r["a"]),int(r["b"]))
                runner.simulate(start,policies[tag],policies[tag],a,tape)
                finish[tag,track]=compare(runner,r,0,a,b)
                counts["races"]+=1
            assert len(finish)==(20 if pair_only else 48)
            for r in swaps:
                if int(r["start"])!=start:
                    continue
                d,c=r["donor"],r["controller"]
                u,v,on=map(int,[r["u"],r["v"],r["change"]])
                assert int(r["seed"])==seed and (begin,end)==(int(r["a"]),int(r["b"]))
                assert r["donor_hash"]==ids[d] and r["controller_hash"]==ids[c]
                tape=[u]*begin+[v if on else u]*(end-begin)+[u]*(256-end)
                # The original branch resumed a saved MuJoCo state. Here the donor
                # always runs from reset. The recipient takes over before action a.
                runner.simulate(start,policies[d],policies[c],begin,tape)
                pose=runner.states[begin]
                assert digest(pose)==r["snapshot"]
                assert np.array_equal(pose,stored[f"{start}_{u}_{d}"])
                forks[u,v,d,c,on]=compare(runner,r,begin,begin,end)
                counts["branches"]+=1
                counts["off_diagonal"]+=int(d!=c)
            assert len(forks)==48
            if example:
                print(f"Training trio {seed}   Reset {start}   Changes at {begin/20:g} and {end/20:g} s")
                print("Track         Atlas       Jolt        Gap (m)")
                gaps=[]
                for name in ["000","111","010","101"]:
                    a,j=[finish[k,name] for k in "AJ"]
                    gaps.append(j-a)
                    print(f"{name:8} {a:11.3f} {j:10.3f} {j-a:+10.3f}")
                print("Balanced switching contrast T = %+.3f m"%((gaps[2]+gaps[3]-gaps[0]-gaps[1])/2))
                print("Handoff    Unchanged    Changed     Effect (m)")
                for dc in ["AA","AJ","JA","JJ"]:
                    x,y=[forks[0,1,*dc,on] for on in (0,1)]
                    print(f"{dc:8} {x:11.3f} {y:10.3f} {y-x:+10.3f}")
    print("Verified",group,seed,dict(counts),flush=True)
    return counts


def jobs(full):
    old=json.loads((ROOT/"design/lock.json").read_text())
    first=old["starts"]["study"]
    if not full:
        return [("study",old["seeds"]["study"][0],"study",first,True)]
    new=json.loads((ROOT/"design/motor.json").read_text())
    out=[]
    for label,seeds,main,other in [("study",old["seeds"]["study"],first,new["timing"]),
                                   ("replication",new["seeds"],new["timing"],first)]:
        for seed in seeds:
            out.append((label,seed,label,main,False))
            out.append((label,seed,"cross",other,False))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all",action="store_true",help="All 24 policy pairs on both sets of starts")
    p.add_argument("-j",type=int,default=4,help="Concurrent CPU workers for --all")
    args=p.parse_args()
    assert args.j>0
    t=time.monotonic()
    if args.all:
        with get_context("fork").Pool(args.j) as pool:
            total=sum(pool.imap_unordered(check,jobs(True)),Counter())
        assert total==dict(races=26624,branches=55296,off_diagonal=27648)
    else:
        total=check(jobs(False)[0])
        assert total==dict(races=48,branches=48,off_diagonal=24)
    print("Exact XML replay passed",dict(total),f"in {time.monotonic()-t:.1f} seconds")

