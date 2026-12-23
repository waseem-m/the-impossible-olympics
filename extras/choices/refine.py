"""Every student starts as an audited PPO rival and retains its observation interface."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from choices import core as c

SEEDS = tuple(range(7101,7113))
WEIGHTS = tuple(f"{k}.{s}" for k in
                ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")
                for s in ("weight","bias"))
PILOT = (("state","advice",8.),("state","advice",24.),("state","exact",1.),
         ("state","winner",1.),("state","reached",8.),("state","greedy",8.),
         ("clock","advice",8.),("clock","exact",1.))
AGES = (0,16,64,128,256)


def read_rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(p,rows):
    with p.open("x") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def base(grid,mode,seed):
    lock = json.loads((grid/"selection.json").read_text())
    assert not lock["tiny"] and seed in SEEDS and mode in ("clock","state")
    assert c.sha(grid/"training.csv")==lock["training"]
    assert c.sha(grid/"clocks.csv")==lock["clocks"]
    rate = lock["mode"][mode]
    row, = [r for r in read_rows(grid/"training.csv")
            if int(r["seed"])==seed and r["mode"]==mode and float(r["rate"])==rate]
    folder = grid/f"{mode}-{round(rate*1e4)}-{seed}"
    setup = json.loads((folder/"complete.json").read_text())
    assert float(row["practice"])==setup["practice"]
    for attr in ("initial","final"):
        assert c.sha(folder/(attr+".pt"))==row[attr]==setup[attr]
    return folder,setup


def prerequisites(root):
    lock = json.loads((root/"grid/selection.json").read_text())
    for name in ("leg-school.npz","leg-practice.npz"):
        assert c.sha(root/name)==lock["sources"][name]
    return c.read(root/"leg-school.npz",c.SCHOOL),c.read(root/"leg-practice.npz",c.PRACTICE)


def parents(root,entries,tune,which="final"):
    state = {}
    for seed,mode,*_ in entries:
        if (seed,mode) in state:
            continue
        folder,meta = base(root/"grid",mode,seed)
        weights = torch.load(folder/(which+".pt"),map_location="cpu",weights_only=True)
        state[seed,mode] = [weights[k] for k in WEIGHTS]
        if which=="final":
            w = [v[None] for v in state[seed,mode]]
            m = c.assess(w,[(seed,mode)],tune)[1][0]
            assert m==meta["practice"], (seed,mode,m,meta["practice"])
    return [torch.stack(p) for p in zip(*(state[a,b] for a,b,*_ in entries))]


@torch.no_grad()
def targets(l,alive,d,temp,hard,reach,greedy):
    """Wait follows either the stochastic or thresholded old student. No label gradient."""
    continuation = torch.where(greedy,torch.where(l>0,torch.inf,-torch.inf),l)
    future = c.wait_cost(continuation,alive,d)
    tilt = ((future-d[None,:,:-1])/temp)
    label = torch.sigmoid(l+tilt)
    oracle,before = c.hindsight(alive,d)
    weights = torch.where(hard,before,alive).float()
    p = alive*l.sigmoid()
    survive = torch.cat((torch.ones_like(p[:,:,:1]),(1-p[:,:,:-1]).cumprod(-1)),-1)
    weights *= torch.where(reach,survive,1.)
    return torch.where(hard,oracle,label),weights/weights.sum((1,2),keepdim=True).clamp_min(1.)


def refine(initial,train,entries,rate,device,ages=AGES):
    assert ages[0]==0 and all(u<v for u,v in zip(ages,ages[1:]))
    seeds,modes,methods,temperatures = zip(*entries)
    assert set(methods)<={"exact","winner","advice","reached","greedy"} and min(temperatures)>0
    x,alive,d = train.tensors(modes,device)
    w = [v.detach().clone().to(device).requires_grad_() for v in initial]
    temp = torch.as_tensor(temperatures,dtype=torch.float32,device=device)[:,None,None]
    hard,reach,greedy,exact = [torch.tensor([m==name for m in methods],device=device)[:,None,None]
                             for name in ("winner","reached","greedy","exact")]
    optim = torch.optim.Adam(w,lr=rate,eps=1e-5)
    history = []
    steps = []
    for index in range(ages[-1]+1):
        l = c.logits(w,x)
        cost = (c.law(l,alive)*d).sum(2).mean(1)
        if index in ages:
            steps.append([v.detach().clone() for v in w])
        if index%8==0:
            teacher,scale = targets(l,alive,d,temp,hard,reach,greedy)
        imit = F.binary_cross_entropy_with_logits(l,teacher,reduction="none")
        loss = torch.where(exact[:,0,0],cost/20,(imit*scale).sum((1,2)))
        optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        norm = c.clip(w)
        history.append(torch.stack([cost.detach(),loss.detach(),norm]))
        if index<ages[-1]:
            optim.step()
    trace = torch.stack(history).cpu().numpy()
    assert np.isfinite(trace).all()
    return [[p.cpu() for p in checkpoint] for checkpoint in steps],trace


def run(root,dest,recipes,rate,device,ages=AGES,which="final"):
    dest.mkdir(parents=True,exist_ok=False)
    begin = monotonic()
    machine = c.hardware(device)
    train,v = prerequisites(root)
    w = parents(root,recipes,v,which)
    print("start",len(recipes),machine,rate,ages,flush=True)
    started = monotonic()
    snapshots,path = refine(w,train,recipes,rate,device,ages)
    fit = monotonic()-started
    print("fitted",round(fit,2),"s",flush=True)
    stats = []
    selection = []
    for u,weights in zip(ages,snapshots,strict=True):
        picks,direct,random,stochastic = c.assess(weights,recipes,v)
        selection.append(picks)
        for j,(s,m,k,t) in enumerate(recipes):
            stats.append(dict(seed=s,mode=m,student=k,temperature=t,rate=rate,step=u,
                              train=path[u,0,j],expected=stochastic[j],metres=direct[j],
                              shuffled=random[j],times=len(set(picks[j]))))
    write(dest/"practice.csv",stats)
    with (dest/"policies.npz").open("xb") as f:
        np.savez_compressed(f,picks=selection,trace=path,
                            **{f"p{i}":torch.stack(data).numpy() for i,data in enumerate(zip(*snapshots))})
    receipt = dict(entries=recipes,init=which,rate=rate,checkpoints=ages,device=device,hardware=machine,
                   torch=torch.__version__,torch_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                   eligible=int(train.active.sum()),labels=int(train.costs.size),
                   presentations=ages[-1]*train.active.size,fit_seconds=fit,total_seconds=monotonic()-begin,
                   source=c.sha(Path(__file__)),core=c.sha(Path(c.__file__)),
                   parents=c.sha(root/"grid/selection.json"),models=c.sha(dest/"policies.npz"),
                   table=c.sha(dest/"practice.csv"))
    with (dest/"receipt.json").open("x") as f:
        json.dump(receipt,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rival",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    for rate in ([.001] if a.check else [.001,.003]):
        recipes = [(s,*arm) for arm in PILOT for s in SEEDS[:1 if a.check else 4]]
        run(a.rival,a.dest/str(round(rate*1e3)),recipes,rate,a.device,(0,8) if a.check else AGES)
