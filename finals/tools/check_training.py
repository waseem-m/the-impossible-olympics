"""QA only. Rebuild one selected Atlas/Jolt *tuning* pair without the restart at round 256.

These duplicated trajectories are never added to the study or used for selection.
All new weights and diagnostics go under a new directory outside the evidence tree.
"""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
import torch

from learning import run
from protocol import ROOT,SEEDS,GRIDS,check,digest

SEED=SEEDS["grid"][0]
CLOCK_FIELDS={"cpu","wall","optimize"}


def read(p):
    return json.loads(p.read_text())


def metrics(p):
    with (p/"metrics.csv").open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            assert CLOCK_FIELDS.issubset(row)
            yield {k:v for k,v in row.items() if k not in CLOCK_FIELDS}


def check_arm(job):
    camp,setting,reference,destination=job
    rate,width=GRIDS["PPO"][setting]
    dest=destination/camp
    pair=f"{SEED}_{camp}"
    first,last=[reference/stage/f"PPO{setting}"/pair for stage in ("grid","advance")]
    assert (first/"256.pt").is_file() and (last/"512.pt").is_file()
    print("Rebuilding without a restart",camp,SEED,rate,width,flush=True)
    new=run(dest,camp,SEED,"PPO",rate,width,512)
    assert new["offset"]==0 and read(last/"done.json")["offset"]==256
    assert read(first/"config.json")==read(last/"config.json")==read(dest/"config.json")
    for k in ("poses","worlds","initial_worlds","final","rounds"):
        assert new[k]==read(last/"done.json")[k],(camp,k)
    with np.load(first/"sample.npz",allow_pickle=False) as a, np.load(dest/"sample.npz",allow_pickle=False) as b:
        assert a.files==b.files
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k])
    compare=[*metrics(first),*metrics(last)]
    fresh=list(metrics(dest))
    assert len(compare)==len(fresh)==512
    for i,(a,b) in enumerate(zip(compare,fresh),1):
        assert a==b,(camp,i,[k for k in a if a[k]!=b[k]])
    checkpoints=sorted(int(p.stem) for p in dest.glob("*.pt"))
    original=sorted(int(p.stem) for d in (first,last) for p in d.glob("*.pt") if p.stem.isdigit())
    assert checkpoints==original and {0,256,512}<=set(original)
    for step in checkpoints:
        file=f"{step}.pt"
        a,b=[torch.load(p/file,map_location="cpu",weights_only=True) for p in
             (first if step<=256 else last,dest)]
        assert set(a)==set(b)
        for k in a:
            assert torch.equal(a[k],b[k]),(camp,step,k)
    result=dict(camp=camp,seed=SEED,setting=setting,matching_rounds=len(fresh),
                matching_columns=sorted(fresh[0]),matching_checkpoints=checkpoints,
                endpoint=new["final"],log_hash=digest(dest/"metrics.csv"))
    print("Verified",camp,len(checkpoints),"checkpoints and all 512 rounds",flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",default=ROOT/"evidence",type=Path,help="Existing evidence directory")
    p.add_argument("--output",required=True,type=Path,help="New result directory for both re-creations")
    a=p.parse_args()
    check()
    source,dest=a.reference.resolve(),a.output.resolve()
    assert not dest.is_relative_to(source) and not dest.is_relative_to(ROOT/"evidence")
    chosen=read(source/"advance/choice.json")["PPO"]
    dest.mkdir(exist_ok=False,parents=True)
    with get_context("fork").Pool(2) as group:
        matched=group.map(check_arm,[(k,chosen,source,dest) for k in ("Atlas","Jolt")])
    (dest/"verified.json").write_text(json.dumps(matched,indent=2)+"\n")

