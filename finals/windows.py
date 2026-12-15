"""Separate discount and rollout-length experiment for 20-second gait stability."""
import argparse
from batch import read
from walk import Walk, config, execute, BASE
from walker_trials import shortlist

SEEDS=(63701,63702)


class Window(Walk):
    def __init__(self,cfg):
        super().__init__(cfg["scaled"],survival=1.)
        self.mult=cfg["reward_scale"]

    def step(self,command):
        o,r,done,trunc,meta=super().step(command)
        return o,r*self.mult,done,trunc,meta


def settings():
    return [(f"windows/{s}_{n}_{int(1000*g)}",
             config(s,True,.00018,rounds=2048,streams=n,gamma=g,reward_scale=.1,taper=512,floor=.000018))
            for s in SEEDS for n in (8,4) for g in (.99,.999)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=8)
    n=p.parse_args().j
    jobs=settings()
    execute(jobs,n)
    for s in SEEDS:
        assert len({read(BASE/f/"config.json")["init"] for f,c in jobs if c["seed"]==s})==1
    shortlist("windows",workers=n)
