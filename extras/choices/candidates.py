"""Fit the full-information students. Never load a challenge in this module."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from choices import core as c,refine as r,combine as m

ORDINARY = (("state","reached",8.),("state","advice",8.),("state","exact",1.),
            ("state","winner",1.),("clock","reached",8.))
SPLIT = (("bridge",1.,0.),("restart",0.,0.))
HERE = Path(__file__).parent
MARKS = (0,64,256)


def registration():
    return {k:c.sha(HERE/k) for k in ("core.py","refine.py","combine.py","PROTOCOL.md","candidates.py")}


def no_tilt(weights,entries,train):
    """Student and detached teacher have identical logits. Directly measure numerical roundoff."""
    x,active,_ = train.tensors([m for _,m,*_ in entries],"cpu")
    w = [p.detach().double().clone().requires_grad_() for p in weights]
    l = c.logits(w,x.double())
    old = l.detach().sigmoid()
    loss = F.binary_cross_entropy_with_logits(l,old,reduction="none")
    ((loss*active).sum((1,2))/active.sum()).sum().backward()
    err = max(float(p.grad.abs().max()) for p in w)
    assert err<1e-12
    return err


def fit(source,dest,device,tiny):
    begin = monotonic()
    hardware = c.hardware(device)
    seeds,ages,cut = (r.SEEDS[:1],(0,8,16),8) if tiny else (r.SEEDS,MARKS,128)
    entries = [(s,*row) for row in ORDINARY for s in seeds]
    r.run(source,dest/"single",entries,m.RATE,device,ages)
    school,v = r.prerequisites(source)
    plans = [(s,"state",a,b) for _,a,b in SPLIT for s in seeds]
    w = r.parents(source,plans,v)
    err = no_tilt([p[:len(seeds)] for p in w],plans[:len(seeds)],school)
    tick = monotonic()
    estimates,trace = m.multi(w,school,plans,device,cut,ages[-1])
    seconds = monotonic()-tick
    index,direct,expected = m.score(estimates,plans,v)
    rows = []
    for j,(s,mode,before,after) in enumerate(plans):
        tag, = [k for k,a,b in SPLIT if (a,b)==(before,after)]
        rows.append(dict(seed=s,mode=mode,student=tag,before=before,after=after,
                        metres=direct[j],expected=expected[j,m.TEMPS.index(1.)]))
    r.write(dest/"staged.csv",rows)
    with (dest/"staged.npz").open("xb") as f:
        np.savez_compressed(f,picks=index,trace=trace,**{f"p{j}":p.numpy() for j,p in enumerate(estimates)})
    receipt = dict(tiny=tiny,seeds=seeds,ages=ages,cut=cut,device=device,hardware=hardware,no_tilt=err,
                   staged=len(plans),split_seconds=seconds,total_seconds=monotonic()-begin,torch=torch.__version__,
                   max_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                   locks=registration(),source=c.sha(source/"grid/selection.json"),
                   files={p.relative_to(dest).as_posix():c.sha(p) for p in sorted(dest.glob("**/*")) if p.is_file()})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Complete",len(entries)+len(plans),"actors, residual",err,"max bytes",receipt["max_bytes"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--tiny",action="store_true")
    args = p.parse_args()
    fit(args.source,args.dest,args.device,args.tiny)
