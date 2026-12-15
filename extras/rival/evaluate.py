"""Freeze the controls, audit the decision rule, then compare on untouched development starts."""
import argparse
import csv
import json
from statistics import mean

import numpy as np
import torch
from rival.track import OUT,BASE,TIMES,COUNT,REGULAR,HZ,entrant,sha
from rival.game import MODES,RATES,SEEDS,UPDATES,BATCH,STEPS,load,label,StopRule,assign,point

METRICS = ("metres","survive","stop_s","weak_s","recovery","at_b","at_b2","at_a",
           "announced","exposed","restored")
DIVISOR = np.array([1,1,HZ,HZ,1,1,1,1,1,1,1])
DRAWS = 12000


def export(path,records):
    with path.open("x") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def ruler(path):
    return StopRule(torch.load(path,weights_only=True,map_location="cpu"))


def trainer(folder,mode,rate,seed,tiny):
    path = OUT/folder/label(mode,rate,seed)
    meta = json.loads((path/"complete.json").read_text())
    assert (meta["mode"],meta["rate"],meta["seed"],meta["tiny"])==(mode,rate,seed,tiny)
    assert meta["initial"]==sha(path/"initial.pt") and meta["final"]==sha(path/"final.pt")
    assert meta["source"]==sha(BASE/"game.py")
    with (path/"progress.csv").open() as file:
        logs = list(csv.DictReader(file))
    assert len(logs)==(2 if tiny else UPDATES)
    for i,r in enumerate(logs,1):
        assert int(r["decisions"])==i*BATCH*STEPS and i==int(r["update"])
        assert sum(int(r[str(t)]) for t in TIMES)==int(r["races"])
    assert meta["decisions"]==int(r["decisions"]) and meta["races"]==int(r["races"])
    return meta,path


def freeze(folder,tiny):
    split = "smoke" if tiny else "practice"
    seeds = SEEDS[:1] if tiny else SEEDS
    path = OUT/folder
    configs = {}
    initials = {}
    runs = []
    for mode in MODES:
        scores = {}
        for rate in RATES:
            for seed in seeds:
                meta,d = trainer(folder,mode,rate,seed,tiny)
                v = load("leg",split)
                chosen = assign(v,mode,ruler(d/"final.pt"))
                assert point(v,chosen)[:,0].mean()==meta["practice"]
                if seed in initials:
                    assert initials[seed]==meta["initial"]
                initials[seed] = meta["initial"]
                runs.append({col:meta[col] for col in
                            ("mode","rate","seed","initial","final","practice","races","decisions","seconds")})
            scores[rate] = mean(row["practice"] for row in runs if row["mode"]==mode and row["rate"]==rate)
        configs[mode] = min(RATES,key=lambda r:(scores[r],r))
    assert len(set(initials.values()))==len(seeds)
    best = {}
    fixed = []
    for name in ("leg","all"):
        v = load(name,split)
        dist = v.outcomes[:,:,0].mean(axis=0)
        best[name] = int(np.argmin(dist))
        for t,d in zip(TIMES,dist):
            fixed.append(dict(runner=entrant(name)["name"],announce=t/HZ,metres=d))
    export(path/"training.csv",runs)
    export(path/"clocks.csv",fixed)
    locked = dict(tiny=tiny,mode=configs,best=best,training=sha(path/"training.csv"),
        clocks=sha(path/"clocks.csv"),protocol=sha(BASE/"PROTOCOL.md"),code=sha(BASE/"evaluate.py"),
        sources={file.name:sha(file) for file in sorted(OUT.glob("*.npz"))
                 if file.stem.split("-")[-1] in ("school","practice")})
    with (path/"selection.json").open("x") as f:
        json.dump(locked,f,indent=2)
    print("locked",configs,"fixed announcements",{k:TIMES[v]/HZ for k,v in best.items()})


def first_left(bank):
    contact = ((bank.sensors[:,:,6]>0)&(bank.sensors[:,:,5]==0)&bank.active)
    return np.where(contact.any(axis=1),contact.argmax(axis=1),COUNT-1)


def histogram(actions):
    return np.bincount(actions,minlength=COUNT)/len(actions)


def reassign(bank,actions):
    """Expected score by start after a uniform permutation of one actor's assignments."""
    return np.einsum("itk,t->ik",bank.outcomes,histogram(actions))


def cross_boot(dist,choices,clock,draws=DRAWS,seed=76299):
    """Pair starts and fit seeds. Recompute a separate timing mixture for each policy."""
    m,n = choices.shape
    assert dist.shape==(n,COUNT)
    gen = np.random.default_rng(seed)
    x = dist[np.arange(n),choices].T
    indicators = np.eye(COUNT)[choices].transpose(1,0,2).reshape(n,-1)
    delta = []
    for i in range(0,draws,300):
        size = min(300,draws-i)
        w = gen.multinomial(n,np.full(n,1/n),size=size)/n
        z = gen.multinomial(m,np.full(m,1/m),size=size)/m
        learn = ((w@x)*z).sum(axis=1)
        time_mix = (w@indicators).reshape(size,m,COUNT)
        overall = np.einsum("bs,bst->bt",z,time_mix)
        shuffled = ((w@dist)*overall).sum(axis=1)
        delta.append(np.column_stack([w@dist[:,clock]-learn,shuffled-learn]))
    return np.concatenate(delta)


def evaluate(folder,tiny):
    dest = OUT/folder
    locked = json.loads((dest/"selection.json").read_text())
    assert locked["tiny"]==tiny and locked["protocol"]==sha(BASE/"PROTOCOL.md")
    assert locked["code"]==sha(BASE/"evaluate.py")
    assert locked["training"]==sha(dest/"training.csv") and locked["clocks"]==sha(dest/"clocks.csv")
    for name,digest in locked["sources"].items():
        assert sha(OUT/name)==digest
    split = "smoke" if tiny else "challenge"
    seeds = SEEDS[:1] if tiny else SEEDS
    with (dest/"training.csv").open() as f:
        trained = {(r["mode"],float(r["rate"]),int(r["seed"])):r["final"] for r in csv.DictReader(f)}
    summary,individual,events,intervals,curves = [],[],[],[],[]
    archive = {}
    for name in ("leg","all"):
        bank = load(name,split)
        n = len(bank.keys)
        runner = entrant(name)["name"]
        fixed = locked["best"][name]
        dist = bank.outcomes[:,:,0]
        fixed_test = int(np.argmin(dist.mean(axis=0)))
        choices = {}
        for mode in MODES:
            plans = []
            rate = locked["mode"][mode]
            for seed in seeds:
                m,src = trainer(folder,mode,rate,seed,tiny)
                assert m["final"]==trained[mode,rate,seed]
                plans.append(assign(bank,mode,ruler(src/"final.pt")))
            choices[mode] = np.stack(plans)
        score = {}
        def keep(method,rows,times=None):
            values = rows.mean(axis=0)/DIVISOR
            assert abs(values[4]-(values[6]-values[5]))<1e-9
            score[method] = values
            summary.append(dict(runner=runner,method=method,**dict(zip(METRICS,values))))
            if times is not None:
                for t,v in zip(TIMES,histogram(times)):
                    events.append(dict(runner=runner,method=method,announce=t/HZ,share=v))
        for tag,j in (("usual",REGULAR),("fixed",fixed),("test-clock",fixed_test)):
            keep(tag,bank.outcomes[:,j],np.full(n,j))
        keep("uniform",bank.outcomes.mean(axis=1),np.arange(COUNT))
        left = first_left(bank)
        keep("left",point(bank,left),left)
        oracle = np.argmin(dist,axis=1)
        keep("hindsight",point(bank,oracle),oracle)
        for mode,plans in choices.items():
            p = np.stack([point(bank,a) for a in plans])
            q = np.stack([reassign(bank,a) for a in plans])
            keep(mode,p.mean(axis=0),plans.ravel())
            keep(mode+"-reassigned",q.mean(axis=0),plans.ravel())
            for seed,a,one,random in zip(seeds,plans,p,q):
                vals = one.mean(axis=0)/DIVISOR
                individual.append(dict(runner=runner,method=mode,seed=seed,**dict(zip(METRICS,vals)),
                    reassigned=random[:,0].mean(),unique_times=len(set(a))))
        for j,t in enumerate(TIMES):
            row = bank.outcomes[:,j].mean(axis=0)/DIVISOR
            curves.append(dict(runner=runner,announce=t/HZ,**dict(zip(METRICS,row))))
        paired = cross_boot(dist,choices["state"],fixed,300 if tiny else DRAWS)
        for col,tag in enumerate(("fixed","state-reassigned")):
            lo,hi = np.quantile(paired[:,col],[.0125,.9875])
            intervals.append(dict(runner=runner,control=tag,benefit=score[tag][0]-score["state"][0],
                                  lower=lo,upper=hi))
        archive[name+"_keys"] = bank.keys
        archive[name+"_outcomes"] = bank.outcomes
        archive[name+"_left"] = left
        for mode,times in choices.items():
            archive[name+"_"+mode] = times
        print(runner,{k:round(float(v[0]),3) for k,v in score.items()},flush=True)
    for file,rows in (("summary",summary),("seeds",individual),("frequencies",events),
                      ("benefit",intervals),("timing",curves)):
        export(dest/(file+".csv"),rows)
    with (dest/"matched.npz").open("xb") as f:
        np.savez_compressed(f,**archive)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("action",choices=("freeze","compare"))
    p.add_argument("--tiny",action="store_true")
    a = p.parse_args()
    (freeze if a.action=="freeze" else evaluate)(a.folder,a.tiny)
