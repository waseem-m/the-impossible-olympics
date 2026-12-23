"""Four paired initialization blocks. School and practice only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from choices import core as c

RECIPES = [(seed,mode,kind,temp) for seed in range(7201,7205)
           for mode in ("state","clock") for kind,temp in
           (("soft",.5),("soft",2.),("soft",8.),("hard",1.),("exact",1.))]


def pilot(root,dest,device):
    start = monotonic()
    hw = c.hardware(device)
    src = root/"leg-school.npz"
    val = root/"leg-practice.npz"
    t = c.read(src,c.SCHOOL,256)
    v = c.read(val,c.PRACTICE,96)
    dest.mkdir(parents=True,exist_ok=False)
    print("fitting",len(RECIPES),"rivals on",hw,flush=True)
    tick = monotonic()
    weights,curve = c.fit(t,RECIPES,256,.003,device)
    seconds = monotonic()-tick
    picks,score,shuffle,soft = c.assess(weights,RECIPES,v)
    groups = defaultdict(list)
    with (dest/"results.csv").open("x") as out:
        log = csv.writer(out,lineterminator="\n")
        log.writerow("seed mode method temperature train_expected deterministic assigned_randomly expected times".split())
        for i,r in enumerate(RECIPES):
            log.writerow([*r,curve[-1,0,i],score[i],shuffle[i],soft[i],len(set(picks[i]))])
            groups[r[1:]].append((score[i],shuffle[i],soft[i]))
    for k,g in groups.items():
        print(k,np.round(np.mean(g,axis=0),4))
    np.savez_compressed(dest/"results.npz",picks=picks,curve=curve,**{f"p{i}":w.numpy() for i,w in enumerate(weights)})
    info = dict(device=device,hardware=hw,torch=torch.__version__,cuda=torch.version.cuda,
                torch_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                fit_seconds=seconds,total_seconds=monotonic()-start,policies=len(RECIPES),updates=256,
                active=int(t.active.sum()),n=len(t.keys),practice=len(v.keys),mean_timing=v.costs.mean(),
                best_clock=v.costs.mean(0).min(),best_per_start=v.costs.min(1).mean(),
                school=c.sha(src),validation=c.sha(val),program=c.sha(Path(__file__)),
                core=c.sha(Path(c.__file__)),csv=c.sha(dest/"results.csv"),arrays=c.sha(dest/"results.npz"))
    (dest/"receipt.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a = p.parse_args()
    pilot(a.source,a.dest,a.device)
