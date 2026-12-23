"""Batched self-imitation of highlights and mixed requests. One optimizer state per actor."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.export import KEYS,SHAPES,params,fingerprint
from academy.train import sha
from teacher import archive as a

MODULE = Path(__file__).parent
BATCH,STEPS = 256,1024
RATES = (.0002,)
MARKS = (256,1024)
TASKS = (*a.TASKS,"race")
MIX = (("stand",42),("recover",43),("run",43))
SETS = {
    "archive":(("race",256),),
    "best":(("best",256),),
    "winners":(("win",256),),
    "highlights":(("clip",256),),
    "blend":(("best",128),("clip",128)),
    "school":(("best",128),*MIX),
    "school-clips":(("best",64),("clip",64),*MIX),
}


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def identity(arrays):
    return fingerprint(x.detach().cpu().numpy() for x in arrays)


def means(path):
    return [torch.from_numpy(v) for v in params(path,"mean").values()]


def safe_load(root,record):
    proof = json.loads((record/"receipt.json").read_text())
    assert proof["program"]==sha(Path(a.__file__))
    for k,h in proof["inputs"].items():
        assert sha(record/k)==h
    info = rows(record/"timelines.csv")
    loops = rows(record/"starts.csv")
    preferred = rows(record/"selected.csv")
    seeds = proof["seeds"]
    count = len(proof["keys"])
    assert len(info)==len(seeds)*len(a.TYPES)*len(a.lineages("academy"))
    assert len(loops)==count*len(info) and len(preferred)==len(seeds)*len(a.TYPES)
    data = []
    pupils = []
    n = 0
    for s in seeds:
        for arm in a.TYPES:
            relevant = [r for r in info if r["arm"]==arm and int(r["seed"])==s]
            fav = a.preferred(relevant)
            assert fav in preferred
            assert [(r["skill"],int(r["unit"])) for r in relevant]==a.lineages(arm)
            pools = {t:[] for t in (*TASKS,"clip","win","best")}
            sources = {}
            for r in relevant:
                t,u = r["skill"],int(r["unit"])
                path = a.source(root,arm,s,u)
                assert sha(path)==r["source"] and identity(means(path))==r["mean"]
                if t!="race" or u==128:
                    sources[t if t!="race" else "graduation"] = path
                if r==fav:
                    sources["rollback"] = path
                f = record/r["file"]
                assert sha(f)==r["data"]
                records = [z for z in loops if z["arm"]==arm and int(z["seed"])==s and
                           z["skill"]==t and int(z["unit"])==u]
                assert [int(z["key"]) for z in records]==proof["keys"]
                with np.load(f,allow_pickle=False) as z:
                    x,y = z["obs"],z["act"]
                    clip,legal = z["clip"]>0,z["legal"]
                    ids = z["episode"]
                assert len(x)==len(y)==len(ids)==int(r["calls"])
                assert x.shape[1]==64 and y.shape[1]==6 and x.dtype==y.dtype==np.float32
                assert np.isfinite(x).all() and abs(y).max()<=1 and (x[:,18]==int(t in ("stand","recover"))).all()
                assert int(r["passes"])==sum(int(z["success"]) for z in records)
                assert int(r["valid_calls"])==int(legal.sum())
                assert int(r["clip_calls"])==int(clip.sum())
                for j,z in enumerate(records):
                    sel = ids==j
                    assert sel.sum()==int(z["actions"]) and clip[sel].sum()==int(z["clips"])
                    assert (legal[sel]==int(z["success"])).all()
                    assert sha256(y[sel].tobytes()).hexdigest()==z["motors"]
                ids = np.arange(n,n+len(x))
                pools[t].append(ids)
                if t=="race":
                    pools["clip"].append(ids[clip])
                    pools["win"].append(ids[legal])
                    if r==fav:
                        pools["best"].append(ids)
                data.append(np.hstack((x,y)))
                n += len(x)
            assert set(sources)==set(a.TASKS)|{"graduation","rollback"}
            pupils.append((s,arm,int(fav["unit"]),sources,{k:np.concatenate(v) for k,v in pools.items()}))
    return np.vstack(data),pupils


def sample(pools,draws,recipe):
    j = 0
    chosen = []
    for tag,num in recipe:
        bucket = pools[tag]
        if not len(bucket):
            return None
        ix = (draws[:,j:j+num]*len(bucket)).astype(np.int64)
        chosen.append(bucket[ix])
        j += num
    assert j==draws.shape[1]==BATCH
    return np.hstack(chosen)


def plan(pupils,total):
    tasks,indices,initial,controls = [],[],[],[]
    for seed,arm,best,source,pools in pupils:
        parent = means(source["graduation"])
        quantiles = np.random.default_rng([643899,seed]).random((total,BATCH))
        for label,path in source.items():
            weights = means(path)
            controls.append((dict(seed=seed,arm=arm,best=best,method=label,age=0,
                                  available=1,digest=identity(weights)),weights))
        for label,recipe in SETS.items():
            ix = sample(pools,quantiles,recipe)
            tag = dict(seed=seed,arm=arm,best=best,method=label)
            if ix is None:
                controls.append((dict(**tag,age=0,available=0,digest=identity(parent)),parent))
                continue
            initial.append(parent)
            tasks.append(tag)
            indices.append(ix)
    return tasks,np.stack(indices,axis=1),[torch.stack(p) for p in zip(*initial)],controls


def forward(w,x):
    for k in (0,2,4):
        x = torch.bmm(x,w[k].transpose(-1,-2))+w[k+1][:,None,:]
        if k<4:
            x = x.tanh()
    return x


def discrepancy(raw,label):
    # Targets are clipped executions. Respect the full half-line of equivalent saturated means.
    residual = raw-label
    zero = (label.abs()==1.) & (label*residual>=0.)
    return residual.masked_fill(zero,0.).square().mean((1,2))


def bound(w):
    square = sum(v.grad.flatten(1).square().sum(1) for v in w)
    length = square.sqrt()
    cap = (1./(length+1e-6)).clamp_max(1.)
    for v in w:
        v.grad.mul_(cap.view(len(cap),*([1]*(v.ndim-1))))
    return length


def fit(data,indices,start,device,marks,rate=.0002):
    assert marks[-1]==len(indices)
    x = torch.from_numpy(data).to(device)
    schedule = torch.as_tensor(indices,device=device)
    w = [v.detach().clone().to(device).requires_grad_() for v in start]
    optim = torch.optim.Adam(w,lr=rate,eps=1e-5)
    checkpoints,hist = [],[]
    for i in range(len(indices)):
        rows = x.index_select(0,schedule[i].reshape(-1)).reshape(len(w[0]),BATCH,70)
        out = forward(w,rows[:,:,:64])
        loss = discrepancy(out,rows[:,:,64:])
        optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        g = bound(w)
        optim.step()
        hist.append(torch.stack((loss.detach(),g)))
        if i+1 in marks:
            checkpoints.append([v.detach().clone() for v in w])
    history = torch.stack(hist).cpu().numpy()
    assert np.isfinite(history).all()
    assert all(int(v["step"])==len(indices) for v in optim.state.values())
    return [[p.cpu() for p in state] for state in checkpoints],history


def configure(device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if device=="cuda":
        assert torch.cuda.is_available()
        torch.cuda.set_per_process_memory_fraction(.32)
        return torch.cuda.get_device_name()
    return "CPU"


def export(dest,policies):
    manifest,contents = [],{}
    for tag,values in policies:
        prefix = "{arm}-{seed}-{method}-{age}".format(**tag)
        assert identity(values)==tag["digest"] and prefix not in {r["key"] for r in manifest}
        manifest.append(dict(key=prefix,**tag))
        for j,(v,shape) in enumerate(zip(values,SHAPES,strict=True)):
            assert tuple(v.shape)==shape and torch.isfinite(v).all()
            contents[f"{prefix}/{j}"] = v.numpy()
    with (dest/"policies.npz").open("xb") as f:
        np.savez_compressed(f,**contents)
    save(dest/"manifest.csv",manifest)
    return len(manifest)


def run(root,record,dest,device,quick):
    dest.mkdir(parents=True,exist_ok=False)
    start,cpu = monotonic(),process_time()
    config = configure(device)
    data,pupils = safe_load(root,record)
    if not quick:
        assert len(pupils)==4
    marks = (3,10) if quick else MARKS
    tasks,indices,w,policies = plan(pupils,marks[-1])
    assert len(tasks)==len(w[0]) and indices.min()>=0 and indices.max()<len(data)
    print("training",len(tasks),"students on",config,"with",len(data),"self-labels",flush=True)
    tick = monotonic()
    steps,hist = fit(data,indices,w,device,marks)
    seconds = monotonic()-tick
    print("fit",round(seconds,3),"s",flush=True)
    for v,group in zip(marks,steps,strict=True):
        for j,item in enumerate(tasks):
            weight = [p[j] for p in group]
            policies.append((dict(**item,age=v,available=1,digest=identity(weight)),weight))
    fitted = []
    for j,item in enumerate(tasks):
        ix = indices[:,j,:]
        fitted.append(dict(**item,initial=identity([p[j] for p in w]),samples=ix.size,
                           unique=len(np.unique(ix)),schedule=sha256(ix.tobytes()).hexdigest(),
                           start=hist[0,0,j],end=hist[-1,0,j],max_norm=hist[:,1,j].max()))
    save(dest/"fits.csv",fitted)
    count = export(dest,policies)
    with (dest/"training.npz").open("xb") as f:
        np.savez_compressed(f,loss=hist[:,0],grad=hist[:,1])
    receipt = dict(fits=len(tasks),marks=list(marks),policies=count,training_actions=len(data),
                   supervised_rows=indices.size,source=sha(Path(__file__)),protocol=sha(MODULE/"HIGHLIGHTS.md"),
                   archive=sha(record/"receipt.json"),torch=torch.__version__,device=device,hardware=config,
                   torch_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                   fit_seconds=seconds,cpu=process_time()-cpu,seconds=monotonic()-start,
                   files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(count,"actors",Counter(x["method"] for x in tasks),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("record",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    run(args.root,args.record,args.dest,args.device,args.quick)
