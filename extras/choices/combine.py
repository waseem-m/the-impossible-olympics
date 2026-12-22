"""Mix counterfactual advice and exact stopping costs. Calibrate only on practice."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from choices import core as c,refine as r

TEMPS = (.1,.25,.5,1.,2.)
BREAKS = (64,128,192,224)
SEQUENTIAL = ((1.,0.),(0.,1.),(1.,1.),(0.,0.))
MIX = (.25,.5,.75,1.,0.)
RATE = .003


def losses(live,d,logit,advice,weight,amount):
    ce = (F.binary_cross_entropy_with_logits(logit,advice,reduction="none")*weight).sum((1,2))
    raw = (c.law(logit,live)*d).sum(-1).mean(-1)
    return (1-amount)*raw/20.+amount*ce,raw


def multi(weights,bank,plans,device,boundary,steps=256):
    """Use the same reset boundary in a batch. Each row is a separate trained policy."""
    x,alive,d = bank.tensors([m for _,m,*_ in plans],device)
    w = [p.detach().clone().to(device).requires_grad_() for p in weights]
    temp = x.new_full((len(w[0]),1,1),8.)
    keep = torch.ones_like(temp,dtype=torch.bool)
    history = []
    for step in range(steps):
        if step in (0,boundary):
            opt = torch.optim.Adam(w,lr=RATE,eps=1e-5)
            fraction = x.new_tensor([p[2+int(step>=boundary)] for p in plans])
        l = c.logits(w,x)
        if step%8==0:
            target,prior = r.targets(l,alive,d,temp,~keep,keep,~keep)
        loss,cost = losses(alive,d,l,target,prior,fraction)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        history.append(torch.stack([loss.detach(),cost.detach(),c.clip(w)]))
        opt.step()
    curve = torch.stack(history).cpu().numpy()
    assert np.isfinite(curve).all()
    return [p.detach().cpu() for p in w],curve


@torch.no_grad()
def score(w,recipes,v,temps=TEMPS):
    x,active,_ = v.tensors([p[1] for p in recipes],"cpu")
    logits = c.logits(w,x).double()
    picks = c.select(logits,active)
    result = []
    for t in temps:
        sharp = logits/t
        assert torch.equal(picks,c.select(sharp,active))
        prob = c.law(sharp,active).numpy()
        np.testing.assert_allclose(prob.sum(-1),1.,rtol=1e-12)
        result.append((prob*v.costs).sum(-1).mean(-1))
    idx = picks.numpy()
    deterministic = v.costs[np.arange(len(active)),idx].mean(1)
    return idx,deterministic,np.array(result).T


def run(root,dest,device,seeds=r.SEEDS[:4],quick=False):
    dest.mkdir(parents=True,exist_ok=False)
    begin = monotonic()
    hardware = c.hardware(device)
    school,v = r.prerequisites(root)
    inputs = [(s,"state") for s in seeds]
    original = r.parents(root,inputs,v)
    n = 16 if quick else 256
    models,history,picks = [],[],[]
    table,summary = [],[]
    for cut in ([0,8,n] if quick else [0,*BREAKS,n]):
        assignments = [(t,t) for t in MIX] if cut==n else ([(0.,0.)] if cut==0 else SEQUENTIAL)
        plans = [(s,m,a,b) for a,b in assignments for s,m in inputs]
        weights = [p.repeat(len(assignments),*([1]*(p.ndim-1))) for p in original]
        t0 = monotonic()
        if cut:
            weights,log = multi(weights,school,plans,device,cut,n)
            history.append(log)
        duration = monotonic()-t0
        index,values,sharp = score(weights,plans,v)
        models.append(weights)
        picks.append(index)
        print("split",cut,len(plans),round(duration,3),flush=True)
        for i,(s,m,a,b) in enumerate(plans):
            tag = dict(cut=cut,before=a,after=b)
            table.append(dict(seed=s,**tag,metres=values[i],**{f"at_{t:g}":v for t,v in zip(TEMPS,sharp[i])}))
        for a,b in assignments:
            mask = [i for i,t in enumerate(plans) if t[2:]==(a,b)]
            scaled = sharp[mask].mean(0)
            summary.append(dict(cut=cut,before=a,after=b,metres=values[mask].mean(),
                                expected=scaled[TEMPS.index(1.)],temperature=TEMPS[np.argmin(scaled)],
                                calibrated=scaled.min()))
    for row in summary:
        row["dominated"] = int(any(q["metres"]<=row["metres"] and q["expected"]<=row["expected"]
                                  and (q["metres"]<row["metres"] or q["expected"]<row["expected"])
                                  for q in summary))
    r.write(dest/"practice.csv",table)
    r.write(dest/"summary.csv",summary)
    with (dest/"policies.npz").open("xb") as f:
        np.savez_compressed(f,**{f"p{i}":torch.cat(batch).numpy() for i,batch in enumerate(zip(*models))},
                            picks=np.vstack(picks),trace=np.concatenate(history,axis=-1))
    receipt = dict(times=len(table)-len(inputs),steps=n,rate=RATE,seeds=seeds,hardware=hardware,
                   seconds=monotonic()-begin,device=device,torch=torch.__version__,
                   memory=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                   hash=sha_sources(),parents=c.sha(root/"grid/selection.json"),
                   files={p.name:c.sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def sha_sources():
    return {p.name:c.sha(p) for p in [Path(__file__),Path(r.__file__),Path(c.__file__),
                                      Path(__file__).parent/"FOLLOWUP.md"]}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = p.parse_args()
    run(args.source,args.dest,args.device,quick=args.quick)
