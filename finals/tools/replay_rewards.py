"""Independent simulator check for the reward trial, including timing and contacts."""
import argparse
from multiprocessing import get_context
import json
from pathlib import Path
import numpy as np
import torch

from replay import Runner, E, actor, csv_rows


@torch.no_grad()
def score(job):
    seed,objective=job
    home=E/"credit"
    plan=json.loads((home/"plan.json").read_text())
    trial=home/objective/str(seed)
    control=actor(trial/"1024.pt")
    world=Runner()
    bank={k:(a,b) for k,a,b in plan["keys"]}
    if seed==plan["post_hoc"]:
        bank={plan["case_start"]:(64,160)}
    observed=set()
    for r in csv_rows(trial/"evaluation.csv"):
        start=int(r["start"])
        a,b=bank[start]
        x,y,z=map(int,r["track"])
        assert x==z
        tape=[x]*a+[y]*(b-a)+[z]*(256-b)
        touches=np.empty(256,dtype=bool)
        world.simulate(start,control,control,a,tape,contacts=touches)
        step=np.diff(world.states[:,1])
        down=np.cos(world.states[1:,3])<0
        removed=np.maximum(step[down],0.).sum()
        effort=np.square(world.actions.astype(float)).sum()
        finish=world.states[-1,1]-world.states[0,1]
        scores={"distance":finish,"effort":finish-.005*effort,"upright":finish-removed}
        output=dict(metres=finish,inverted=down.sum()/20.,drag=touches.sum()/20.,
                    score=scores["upright"],effort=effort,gain_removed=removed,
                    training_objective=scores[objective])
        for k,v in output.items():
            tol=1.e-5 if k=="training_objective" else 1.e-9
            assert abs(float(r[k])-v)<tol,(job,start,r["track"],k,r[k],v)
        key=(start,r["track"])
        assert key not in observed and r["objective"]==objective and int(r["seed"])==seed
        observed.add(key)
    scripts=["222"] if seed==plan["post_hoc"] else [
        "000","111","222","333","010","101","020","202","030","303"]
    assert observed=={(start,t) for start in bank for t in scripts}
    print("Rebuilt",len(observed),"reward trials",seed,objective,flush=True)
    return len(observed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=4)
    args=parser.parse_args()
    plan=json.loads((E/"credit"/"plan.json").read_text())
    tasks=[(s,k) for s in [plan["post_hoc"],*plan["seeds"]] for k in ("distance","effort","upright")]
    with get_context("fork").Pool(args.j) as pool:
        count=sum(pool.imap_unordered(score,tasks))
    assert count==2883
    print("Independent reward replay passed for",count,"races.")

