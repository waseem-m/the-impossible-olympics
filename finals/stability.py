"""Continue two specific walkers and replicate scaled training independently."""
from pathlib import Path
import argparse
from walk import config, execute, VALID, BASE, ROOT
from walker_trials import checkpoint, test_group, shortlist

ORIGINS={"raw":("alternating",832),"scaled":("scale/63022_1_1",1024)}
REPS=(63601,63602,63603,63604)

def branches():
    arms=[]
    for prefix,(owner,epoch) in ORIGINS.items():
        source,cfg=checkpoint(owner,epoch)
        for lr in (1,3,6):
            options=config(63511,cfg.get("scaled",False),lr/100000,rounds=512,interval=32,
                           init=str(source.relative_to(ROOT)),parent=owner,prior=epoch)
            arms.append((f"stability/{prefix}_{lr}",options))
    return arms

def repeats():
    return [(f"repeat/{seed}",config(seed,True,.0001,rounds=3072,taper=1536,floor=.00001)) for seed in REPS]

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("families",nargs="+",choices=("stability","repeat","parents"))
    p.add_argument("-j",type=int,default=6)
    a=p.parse_args()
    for family in a.families:
        if family=="parents":
            test_group(list(ORIGINS.values()),VALID,BASE/"parents",a.j)
        else:
            execute(branches() if family=="stability" else repeats(),a.j)
            shortlist(family,workers=a.j)
