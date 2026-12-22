"""Learn a single actor from alternative timing outcomes within one career."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.export import fingerprint
from academy.train import sha
from teacher import distil as d,relay as r,sprint_score as screen

FULL = ("all","legal","fastest","blend","closing")
ROUTED = ("closing-head","fastest-head")
METHODS = FULL+ROUTED
MAP = {"closing-head":"closing","fastest-head":"fastest"}
FIXED = {"blend":"half","closing":"early-688"}
TICK = 688
LIMIT = 1.-(TICK-.5)/1500.
SIZE = 256
UPDATES = 1024
SEED = 86422
COST = {a:.0002 if a in ROUTED else .00002 for a in METHODS}
RULES = r.HERE/"CLOSING.md"
torch.set_num_threads(1)


def decisions(source):
    """One row per actual decision. No scalar exam score is part of any input."""
    rows = screen.check_training(source)
    total = sum(int(item["steps"]) for item in rows)
    X = np.empty((total,419),np.float32)
    index = []
    n = 0
    for item in rows:
        file = source/f"raw/{item['skill']}-{item['key']}-{item['method']}.npz"
        assert sha(file)==item["archive"]
        length = int(item["steps"])
        with np.load(file,allow_pickle=False) as z:
            assert z["x"].shape==(length,413) and z["u"].shape==(length,6)
            X[n:n+length,:413],X[n:n+length,413:] = z["x"],z["u"]
        index.append(dict(skill=item["skill"],key=int(item["key"]),method=item["method"],
                          first=n,length=length,rank=r.rank(item)))
        n += length
    assert n==total and np.isfinite(X).all() and (abs(X[:,413:])<=1).all()
    return X,index


def pool(index):
    bins = {}
    for i,row in enumerate(index):
        bins.setdefault((row["skill"],row["key"]),[]).append(i)
    menus,counts = [],[]
    for (t,k),ids in bins.items():
        assert [index[i]["method"] for i in ids]==list(r.LABELS)
        valid = [i for i in ids if index[i]["rank"]<=6000]
        first = min(valid,key=lambda j:index[j]["rank"]) if valid else ids[0]
        ctrl = {label:[ids[r.LABELS.index(name)]] for label,name in FIXED.items()}
        menus.append(dict(all=ids,legal=valid or [ids[0]],fastest=[first],**ctrl))
        counts.append(dict(skill=t,key=k,valid=len(valid),winner=index[first]["method"],fallback=int(not valid)))
    return menus,counts


def schedule(index,updates=UPDATES,seed=SEED):
    menus,counts = pool(index)
    rng = np.random.default_rng(seed)
    base = np.array([v["first"] for v in index])
    lengths = np.array([v["length"] for v in index])
    a,b,c = rng.random((3,updates,SIZE))
    race = (a*len(menus)).astype(int)
    branches = np.zeros((len(FULL),len(menus),len(r.LABELS)),int)
    choices = np.zeros((len(FULL),len(menus)),int)
    for k,method in enumerate(FULL):
        for j,menu in enumerate(menus):
            ids = menu[method]
            choices[k,j] = len(ids)
            branches[k,j,:len(ids)] = ids
    sample,entries = [],[]
    for k,method in enumerate(FULL):
        path = branches[k,race,(b*choices[k,race]).astype(int)]
        offsets = (c*lengths[path]).astype(int)
        assert (offsets>=0).all() and (offsets<lengths[path]).all()
        sample.append(base[path]+offsets)
        counts_used = Counter(index[i]["method"] for i in path.ravel())
        entries.append(dict(method=method,**{k:counts_used[k] for k in r.LABELS}))
    for tag in ROUTED:
        i = FULL.index(MAP[tag])
        sample.append(sample[i])
        entries.append(dict(entries[i],method=tag))
    return np.stack(sample,axis=1),entries,counts


def advance(x,idx,initial,device):
    assert tuple(idx.shape[1:])==(len(METHODS),SIZE)
    full = [layer.expand(len(FULL),*layer.shape).clone().to(device).requires_grad_(True)
            for layer in initial]
    frozen = [layer.expand(len(ROUTED),*layer.shape).clone().to(device) for layer in initial]
    heads = [layer.clone().requires_grad_(True) for layer in frozen[4:]]
    train = torch.optim.Adam([dict(params=full,lr=COST[FULL[0]]),
                              dict(params=heads,lr=COST[ROUTED[0]])],eps=1e-5)
    logs = []
    for index in idx:
        rows = x.index_select(0,index.reshape(-1)).reshape(len(METHODS),SIZE,419)
        inputs,labels = rows[:,:,:413],rows[:,:,413:]
        y = d.forward(full,inputs[:len(FULL)])
        z = inputs[len(FULL):]
        student = d.forward(frozen[:4]+heads,z)
        old = d.forward(frozen,z)
        active = z[:,:,17:18]<=LIMIT
        z = torch.where(active,student,old)
        loss = d.discrepancy(torch.cat((y,z),dim=0),labels)
        train.zero_grad(set_to_none=True)
        loss.sum().backward()
        norm = torch.cat((d.bound(full),d.bound(heads)))
        train.step()
        logs.append(torch.stack((loss.detach(),norm)))
    assert len(train.state)==8
    assert all(int(item["step"])==len(idx) for item in train.state.values())
    states = [[p[j].detach().cpu() for p in full] for j in range(len(FULL))]
    for j in range(len(ROUTED)):
        states.append([w[j].detach().cpu() for w in frozen+heads])
    history = torch.stack(logs).cpu().numpy()
    assert np.isfinite(history).all() and all(torch.isfinite(w).all() for state in states for w in state)
    return states,history


def initial():
    return [r.weights("early")[name] for name in r.KEYS]


def act(state,x):
    layers = state[:6] if len(state)==6 or float(x[17])>LIMIT else state[:4]+state[6:]
    return r.motor(dict(zip(r.KEYS,layers,strict=True)),x)


def fit(source,dest,device,quick):
    start,cpu = monotonic(),process_time()
    dest.mkdir(parents=True,exist_ok=False)
    backend = d.configure(device)
    updates = 3 if quick else UPDATES
    X,index = decisions(source)
    ids,samples,menus = schedule(index,updates)
    assert len(menus)==len(r.TASKS)*len(r.TRAIN)
    print("Loaded",len(X),"commands",len(index),"branches",backend,flush=True)
    x = torch.from_numpy(X).to(device)
    indices = torch.as_tensor(ids,device=device)
    begin = monotonic()
    states,history = advance(x,indices,initial(),device)
    elapsed = monotonic()-begin
    data,profiles,logs = {},[],[]
    for j,(m,params) in enumerate(zip(METHODS,states,strict=True)):
        values = [v.numpy() for v in params]
        if m in ROUTED:
            for a,b in zip(params[:6],initial(),strict=True):
                assert torch.equal(a,b)
            trained = 390
        else:
            trained = sum(v.size for v in values)
        for i,z in enumerate(values):
            data[f"{m}/{i}"] = z
        threshold = (X[ids[:,j],17]<=LIMIT)
        profiles.append(dict(student=m,rate=COST[m],trainable=trained,stored=sum(v.size for v in values),
                             presentations=threshold.size,active=threshold.sum() if m in ROUTED else threshold.size,
                             schedule=r.digest(ids[:,j]),weights=fingerprint(values)))
        for k in range(0,updates,32):
            h = history[k:k+32,:,j]
            logs.append(dict(student=m,first=k+1,last=k+len(h),loss=h[:,0].mean(),gradient=h[:,1].mean()))
    save(dest/"paths.csv",samples)
    save(dest/"feedback.csv",menus)
    save(dest/"students.csv",profiles)
    save(dest/"loss.csv",logs)
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**data)
    doc = dict(seed=SEED,hardware=backend,device=device,torch=torch.__version__,numpy=np.__version__,
               quick=quick,training=sha(source/"training.csv"),data=r.digest(X),updates=updates,
               source=sha(Path(__file__)),parent=sha(r.LIBRARY/"actors.npz"),rules=sha(RULES),
               batch=SIZE,indices=r.digest(ids),seconds=monotonic()-start,optimization=elapsed,
               cpu=process_time()-cpu,max_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
               files={f.name:sha(f) for f in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    print("Trained",len(METHODS),updates,"steps in",round(elapsed,2),"s, peak",doc["max_bytes"],flush=True)


def recover(folder,quick=False):
    receipt = r.read(folder/"receipt.json")
    assert receipt["source"]==sha(Path(__file__)) and receipt["rules"]==sha(RULES)
    assert receipt["training"]==sha(screen.PUBLIC/"relay/training.csv") and receipt["quick"]==quick
    assert receipt["updates"]==(3 if quick else UPDATES) and receipt["batch"]==SIZE
    assert receipt["seed"]==SEED and receipt["parent"]==sha(r.LIBRARY/"actors.npz")
    assert all(sha(folder/k)==h for k,h in receipt["files"].items())
    students = {}
    with np.load(folder/"actors.npz",allow_pickle=False) as z:
        for m,row in zip(METHODS,r.rows(folder/"students.csv"),strict=True):
            assert row["student"]==m and float(row["rate"])==COST[m]
            v = [z[f"{m}/{i}"] for i in range(8 if m in ROUTED else 6)]
            assert fingerprint(v)==row["weights"] and sum(p.size for p in v)==int(row["stored"])
            assert int(row["presentations"])==receipt["updates"]*SIZE
            if m in ROUTED:
                for a,b in zip(v[:6],initial(),strict=True):
                    np.testing.assert_array_equal(a,b.numpy())
            students[m] = [torch.from_numpy(w) for w in v]
    return students


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("source",type=Path)
    a.add_argument("dest",type=Path)
    a.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    fit(args.source,args.dest,args.device,args.quick)
    recover(args.dest,args.quick)
