"""Fit only the 390-weight conditional readout to eight new collections. One Adam state per fit."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.train import sha
from teacher import distil as d,finish as f,overtime as o,relay as r

GUIDE = "early-688"
PUBLIC = o.s.PUBLIC/"stride"
RATE = f.COST[o.FIT]


def draw(bases,lengths,seed,updates):
    """Consume all three matched uniforms as in Stage E. Only one route is eligible."""
    a,_,c = np.random.default_rng(seed).random((3,updates,f.SIZE))
    race = (a*len(bases)).astype(int)
    return np.asarray(bases)[race]+(c*np.asarray(lengths)[race]).astype(int)


def optimize(data,tape,device):
    n = tape.shape[1]
    assert tuple(tape.shape)==(len(tape),n,f.SIZE)
    frozen = [w.expand(n,*w.shape).clone().to(device) for w in f.initial()]
    heads = [w.clone().requires_grad_() for w in frozen[4:]]
    learner = torch.optim.Adam(heads,lr=RATE,eps=1e-5)
    logs = []
    for index in tape:
        current = data.index_select(0,index.flatten()).reshape(n,f.SIZE,419)
        x,y = current[:,:,:413],current[:,:,413:]
        pred = d.forward(frozen[:4]+heads,x)
        base = d.forward(frozen,x)
        raw = torch.where(x[:,:,17:18]<=f.LIMIT,pred,base)
        loss = d.discrepancy(raw,y)
        learner.zero_grad(set_to_none=True)
        loss.sum().backward()
        norm = d.bound(heads)
        learner.step()
        logs.append(torch.stack((loss.detach(),norm)))
    assert all(int(v["step"])==len(tape) for v in learner.state.values())
    final = [[v[i].detach().cpu() for v in frozen+heads] for i in range(n)]
    history = torch.stack(logs).cpu().numpy()
    assert np.isfinite(history).all()
    return final,history


def parity(prev,device):
    """Rebuild the *original* Stage E student using the independent readout-only code."""
    archive = o.s.PUBLIC/"finish"
    expected = f.recover(archive)[o.FIT]
    index = o.s.check_training(prev)
    total = sum(int(v["steps"]) for v in index)
    pool = np.zeros((sum(int(v["steps"]) for v in index if v["method"]==GUIDE),419),np.float32)
    a,b,lengths = [],[],[]
    i,j = 0,0
    for v in index:
        count = int(v["steps"])
        if v["method"]==GUIDE:
            p = prev/f"raw/{v['skill']}-{v['key']}-{GUIDE}.npz"
            assert sha(p)==v["archive"]
            with np.load(p,allow_pickle=False) as z:
                pool[j:j+count,:413]=z["x"]
                pool[j:j+count,413:]=z["u"]
            a.append(i)
            b.append(j)
            lengths.append(count)
            j += count
        i += count
    assert i==total and j==len(pool)
    original = draw(a,lengths,f.SEED,f.UPDATES)
    label, = [v for v in r.rows(archive/"students.csv") if v["student"]==o.FIT]
    assert r.digest(original)==label["schedule"]
    ids = draw(b,lengths,f.SEED,f.UPDATES)
    # Test a compact replay of the Stage E computation against the public student.
    fitted,_ = optimize(torch.from_numpy(pool).to(device),torch.as_tensor(ids[:,None,:],device=device),device)
    difference = max(float((x-y).abs().max()) for x,y in zip(fitted[0],expected,strict=True))
    same = d.identity(fitted[0])==label["weights"]
    for x,y in zip(fitted[0],expected,strict=True):
        torch.testing.assert_close(x,y,rtol=5e-5,atol=3e-6)
    print("Original schedule matched. Max abs:",difference,"byte equal:",same,flush=True)
    return dict(used=len(pool),schedule=label["schedule"],expected=label["weights"],
                rebuilt=d.identity(fitted[0]),equal=same,max_abs=difference)


def records(folder,quick):
    rows = o.check(folder,"collect",quick,True)
    selected = [v for v in rows if v["method"]==GUIDE]
    n = sum(int(v["steps"]) for v in selected)
    data = np.empty((n,419),np.float32)
    indices,origins = [],[]
    count = 0
    for j in (o.SETS[:1] if quick else o.SETS):
        base,lengths = [],[]
        group = [row for row in selected if int(row["key"]) in o.practice(j)]
        assert len(group)==(2 if quick else 48)
        for v in group:
            filename = folder/f"raw/{v['skill']}-{v['key']}.npz"
            size = int(v["steps"])
            with np.load(filename,allow_pickle=False) as z:
                data[count:count+size,:413] = z["x"]
                data[count:count+size,413:] = z["u"]
            lengths.append(size)
            base.append(count)
            count += size
        seed = 86700+j
        ids = draw(base,lengths,seed,4 if quick else f.UPDATES)
        indices.append(ids)
        origins.append(dict(group=j,seed=seed,collected=sum(lengths),calls=ids.size,
                            active=int((data[ids,17]<=f.LIMIT).sum()),schedule=r.digest(ids)))
    assert count==len(data) and np.isfinite(data).all() and (abs(data[:,413:])<=1).all()
    return data,np.stack(indices,axis=1),origins


def train(source,dest,device,quick,prev):
    begin,cpu = monotonic(),process_time()
    dest.mkdir(parents=True,exist_ok=False)
    backend = d.configure(device)
    proof = parity(prev,device) if prev else None
    if not quick:
        assert proof is not None
    data,indices,origins = records(source,quick)
    x,ids = torch.from_numpy(data).to(device),torch.as_tensor(indices,device=device)
    start = monotonic()
    students,history = optimize(x,ids,device)
    seconds = monotonic()-start
    heads,curves = {},[]
    for j,(state,entry) in enumerate(zip(students,origins,strict=True)):
        entry["weights"] = d.identity(state)
        for param,target in zip(state[:6],f.initial(),strict=True):
            assert torch.equal(param,target)
        for k,param in enumerate(state[6:]):
            heads[f"{j}/{k}"] = param.numpy()
        for i in range(0,len(indices),32):
            block = history[i:i+32,:,j]
            curves.append(dict(group=j,begin=i+1,end=i+len(block),
                               loss=block[:,0].mean(),gradient=block[:,1].mean()))
    save(dest/"curve.csv",curves)
    with (dest/"output.npz").open("xb") as file:
        np.savez_compressed(file,**heads)
    doc = dict(source=sha(Path(__file__)),versions=o.code(),quick=quick,parity=proof,rate=RATE,device=device,
               actor=sha(dest/"output.npz"),curve=sha(dest/"curve.csv"),torch=torch.__version__,hardware=backend,
               runner=sha(source/"receipt.json"),decisions=len(data),records=r.digest(data),fits=origins,
               updates=len(indices),size=f.SIZE,cpu=process_time()-cpu,seconds=monotonic()-begin,training=seconds,
               peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0)
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(len(students),"students",seconds,"s",backend)


def restore(dest,origin,quick=False):
    doc = r.read(dest/"receipt.json")
    assert doc["versions"]==o.code() and doc["source"]==sha(Path(__file__))
    assert doc["runner"]==sha(origin/"receipt.json") and doc["quick"]==quick
    assert doc["curve"]==sha(dest/"curve.csv") and doc["actor"]==sha(dest/"output.npz")
    assert doc["size"]==f.SIZE and doc["rate"]==RATE and doc["updates"]==(4 if quick else f.UPDATES)
    if not quick:
        assert doc["parity"]["max_abs"]<.00002
    records = [row for row in o.check(origin,"collect",quick) if row["method"]==GUIDE]
    assert doc["decisions"]==sum(int(row["steps"]) for row in records)
    pupils = {}
    offset = 0
    with np.load(dest/"output.npz",allow_pickle=False) as z:
        assert len(z.files)==2*len(doc["fits"])
        for j,entry in zip(o.SETS[:1] if quick else o.SETS,doc["fits"],strict=True):
            lengths = [int(v["steps"]) for v in records if int(v["key"]) in o.practice(j)]
            starts = np.cumsum([offset,*lengths[:-1]])
            assert entry["group"]==j and entry["seed"]==86700+j and entry["collected"]==sum(lengths)
            schedule = draw(starts,lengths,entry["seed"],doc["updates"])
            assert r.digest(schedule)==entry["schedule"] and entry["calls"]==schedule.size
            phase = np.repeat(starts,lengths)
            assert entry["active"]==int(((schedule-phase[schedule-offset])>=f.TICK).sum())
            state = f.initial()+[torch.from_numpy(z[f"{j}/{k}"]) for k in range(2)]
            assert all(v.isfinite().all() for v in state) and d.identity(state)==entry["weights"]
            pupils[j] = state
            offset += sum(lengths)
    return pupils


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--train",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--previous",type=Path)
    args = p.parse_args()
    if args.train:
        train(args.source,args.dest,args.device,args.quick,args.previous)
    print(len(restore(args.dest,args.source,args.quick)),"readouts checked")
