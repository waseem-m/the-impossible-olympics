"""Count every completed attempt, including unsuccessful checkpoints and parents."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from statistics import mean
from practice import ROOT,OUT,save,origin,sha
from measure import export

# Seeds and provenance of the predecessor releases are documented in the
# roster files, Live training design and legacy 20-second policy archive.
BASE={"Walker":3080192,"Root":512*2048,"COM":512*2048,
      **{n:2048*400*6 for n in ("Blitz","Jolt","Atlas")}}


def designs():
    for file in sorted((ROOT/"design").glob("*.json")):
        d=json.loads(file.read_text())
        if isinstance(d,dict) and d and all(isinstance(v,dict) and "task" in v and "rounds" in v for v in d.values()):
            for k,cfg in d.items():
                assert k.split("/")[0]==file.stem
                yield k,cfg


def parent(cfg):
    if not cfg.get("init"):
        return None
    name=cfg["init"]
    if name in BASE:
        return name
    path=Path(name)
    assert path.suffix==".pt" and path.parts[0]=="results"
    return str(path.with_suffix("").relative_to("results"))


@lru_cache(None)
def history(name):
    if name in BASE:
        return [(name,BASE[name],BASE[name])]
    key,round_id=name.rsplit("/",1)
    meta=json.loads((OUT/key/"config.json").read_text())
    cfg=meta["cfg"]
    step=cfg.get("size",2048)*int(round_id)
    physical=step
    if cfg.get("hold",1)>1:
        # A decision can finish after only part of its holding period.
        z=progress(key)[int(round_id)-1]
        physical=sum(int(z[t]) for t in ("earth","moon","ice","leg"))
        assert step<=physical<=step*cfg["hold"]
    before=history(parent(cfg)) if parent(cfg) else []
    return before+[(name,step,physical)]


def cost(name):
    h=history(name)
    return dict(source=name,parent_chain=" + ".join(x for x,_,_ in h),
                ancestry_decisions=sum(n for _,n,_ in h),ancestry_periods=sum(p for _,_,p in h))


def progress(key):
    with (OUT/key/"progress.csv").open() as f:
        return list(csv.DictReader(f))


def check(key,cfg):
    folder=OUT/key
    read=lambda f:json.loads((folder/f).read_text())
    meta=read("config.json")
    assert meta["cfg"]==cfg,(key,meta["cfg"],cfg)
    assert sha(folder/"0.pt")==meta["initial"]
    assert meta["parent"]==(sha(origin(cfg["init"])) if cfg.get("init") else None)
    first=read("first.json")
    assert len(first)==8 and all(len(h)==64 for h in first.values())
    d=read("done.json")
    end=cfg["rounds"]
    last=sha(folder/f"{end}.pt")
    assert last==d["final"]
    size=cfg.get("size",2048)
    a=meta["args"]
    assert d["steps"]==meta["steps"]==end*size
    assert a["n_steps"]*cfg.get("streams",16)==size
    assert a["gamma"]==cfg.get("gamma",.99) and a["gae_lambda"]==cfg.get("lam",.95)
    assert a["clip_range"]==cfg.get("clip",.2) and a["device"]=="cpu"
    assert a["learning_rate"]==cfg["lr"] and a["seed"]==cfg["seed"]
    assert a["batch_size"]==cfg.get("batch",256) and a["n_epochs"]==cfg.get("epochs",8)
    assert not a["use_sde"] and not a["normalize_advantage"]
    assert a["ent_coef"]==0 and a["vf_coef"]==.5 and a["max_grad_norm"]==.5
    assert a["target_kl"] is None and a["clip_range_vf"] is None
    rows=progress(key)
    assert len(rows)==end
    for i,z in enumerate(rows,1):
        assert int(z["round"])==i and int(z["steps"])==i*size
        assert all(math.isfinite(float(v)) for k,v in z.items() if k!="explained_variance")
        rate=cfg.get("floor",cfg["lr"])
        target=rate+(1.-i/end)*(cfg["lr"]-rate)
        assert abs(float(z["learning_rate"])-target)<1e-12
        if cfg.get("tallies"):
            actual=sum(int(z[k]) for k in ("earth","moon","ice","leg"))
            assert i*size<=actual<=i*size*cfg.get("hold",1)
    expected=set(range(cfg.get("interval",128),end+1,cfg.get("interval",128)))|{end}
    assert {int(p.stem) for p in folder.glob("*.pt")}==expected|{0}
    with (folder/"screen.csv").open() as f:
        screens=list(csv.DictReader(f))
    assert Counter((int(z["round"]),int(z["key"]),z["event"]) for z in screens)==Counter(
        (t,k,w) for t in expected for k,w in meta["screen"])
    assert all(90101<=int(z["key"])<=90105 for z in screens)
    actual=history(f"{key}/{end}")[-1][2]
    z=rows[-1]
    early=min(32,len(rows))
    averages=lambda values,k:mean(float(v[k]) for v in values)
    return dict(trial=key,task=cfg["task"],seed=cfg["seed"],parent=parent(cfg) or "",
                rounds=end,decisions=d["steps"],periods=actual,worker_seconds=d["wall"],
                steps_per_second=d["steps"]/d["wall"],width=cfg.get("width",64),
                learning_rate=cfg["lr"],floor=cfg.get("floor",cfg["lr"]),
                discount=a["gamma"],gae_lambda=a["gae_lambda"],clip=a["clip_range"],
                epochs=a["n_epochs"],batch=a["batch_size"],screens=len(screens),
                **{k:z.get(k) for k in ("earth","moon","ice","leg","episodes","hits","clean","falls")},
                **{p+"_"+k:averages(values,k) for p,values in (("first",rows[:early]),("last",rows[-early:]))
                  for k in ("std","saturation","clip_fraction","approx_kl","reward")},
                final_sha256=last,**cost(f"{key}/{end}"))


def ledger(out=None):
    all_cfg=list(designs())
    assert len(all_cfg)==len(dict(all_cfg))
    present={str(p.parent.relative_to(OUT)) for p in OUT.glob("*/*/config.json")}
    assert present<=set(dict(all_cfg)),present-set(dict(all_cfg))
    data=[]
    pending=[]
    for key,cfg in all_cfg:
        if not (OUT/key/"done.json").exists():
            pending.append(key)
        else:
            data.append(check(key,cfg))
    if out:
        if pending:
            raise ValueError(f"Unfinished practice {pending}")
        out.mkdir(parents=True,exist_ok=False)
        export(out/"cost.csv",data)
        save(out/"training.json",dict(attempts=len(data),samples=sum(z["decisions"] for z in data),
                    periods=sum(z["periods"] for z in data),worker_hours=sum(z["worker_seconds"] for z in data)/3600,
                    csv=sha(out/"cost.csv")))
    for task in ("cat","walk","physics","pool"):
        r=[z for z in data if z["task"]==task]
        print(task,len(r),"runs",sum(z["decisions"] for z in r),"policy decisions")
    print("Remaining jobs",len(pending))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    ledger(args.out)

