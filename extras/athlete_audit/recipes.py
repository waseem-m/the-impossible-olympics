"""Extract comparable training settings for confirmed dispositions."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from athlete_audit.benchmark import ARCHIVE, CLASSROOM, EXTRAS, ROOT, csv_rows, put, read, sha
from athlete_audit.report import receipt


def extract(folder,out):
    records,results,_,_=receipt(folder,"confirm")
    roster = {v["name"]:v for v in read(CLASSROOM/"roster.json")["runners"].values()}
    ledger = {r["trial"]:r for r in csv_rows(EXTRAS/"results/ledger/cost.csv")}
    cols=("id","checkpoint","group","body","inputs","action_width","view","training_task","parent",
          "cumulative_decisions","learning_rate","rate_floor","discount","gae","ppo_epochs",
          "training_warning","clock_floor","height_reference","fixed_reference","range_preview",
          "landing","phase","train_reward_parameters")
    with out.open("x",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=cols)
        writer.writeheader()
        for i in results:
            r=records[i]
            p=ROOT/r["path"]
            if p.suffix==".npz":
                with np.load(p,allow_pickle=False) as f:
                    n,action=f["arr_0"].shape[1],f["arr_4"].shape[0]
            else:
                sd=torch.load(p,map_location="cpu",weights_only=True)
                n=sd["mlp_extractor.policy_net.0.weight"].shape[1]
                action=sd["action_net.bias"].shape[0]
            cfg=r["recipe"].copy()
            task=cfg.get("task")
            if r["group"] in ("tier1","tier1-running") and r["schema"]=="tier1":
                task="running "+r["name"].rsplit("-",1)[-1].split()[-1]
                body=r["body"]
                cfg.update(gamma=1 if body=="cat" else .99,lam=.95,epochs=10)
                if task.split()[-1] in ("T8","random"):
                    cfg.update(lr=.00003,floor=.00003)
                else:
                    cfg.update(lr=.0003 if body=="cat" else .0001,
                               floor=.00003 if body=="cat" else .00001)
            source=r["source"]
            if r["name"] in roster:
                source=roster[r["name"]]["source"]
            base,_,age=source.rpartition("/")
            total=r["lifetime"]
            l=ledger.get(base)
            if not total and l and age.isnumeric():
                prior=int(l["ancestry_decisions"])-int(l["decisions"])
                per_update=int(l["decisions"])//int(l["rounds"])
                total=prior+int(age)*per_update
            rewards=["bonus","beyond","hit","fall","survival","upright","pace","target_speed",
                     "through","finish_bonus","factor","precision_weight","balance","economy"]
            reward_log="; ".join(k+"="+str(cfg[k]) for k in rewards if k in cfg)
            writer.writerow(dict(id=i,checkpoint=r["name"],group=r["group"],body=r["body"],
                inputs=n,action_width=action,view=r["view"],training_task=task,
                parent=Path(cfg["init"]).stem if cfg.get("init") and Path(cfg["init"]).is_absolute() else cfg.get("init"),
                cumulative_decisions=total,learning_rate=cfg.get("lr"),rate_floor=cfg.get("floor"),
                discount=cfg.get("gamma"),gae=cfg.get("lam"),ppo_epochs=cfg.get("epochs"),
                training_warning=cfg.get("alert"),clock_floor=cfg.get("clock_floor"),
                height_reference=cfg.get("height_reference"),fixed_reference=cfg.get("fixed_reference"),
                range_preview=cfg.get("preview_extent") if cfg.get("range_preview") else "",
                landing=cfg.get("landing"),phase=cfg.get("phase"),train_reward_parameters=reward_log))


def horizon_match(output):
    long=ARCHIVE/"horizon/wide"
    short=ARCHIVE/"horizon/wideShort"
    path=[d/"config.json" for d in (long,short)]
    a,b=[read(p) for p in path]
    left,right=a["cfg"],b["cfg"]
    changed={k:[left.get(k),right.get(k)] for k in sorted(left.keys()|right.keys())
             if left.get(k)!=right.get(k)}
    assert changed=={"lam":[.995,.95]}
    assert {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}=={"cfg","args"}
    assert {k for k in a["args"].keys()|b["args"].keys()
            if a["args"].get(k)!=b["args"].get(k)}=={"gae_lambda"}
    m,n=[torch.load(d/"0.pt",weights_only=True,map_location="cpu") for d in (long,short)]
    assert m.keys()==n.keys() and all(torch.equal(m[k],n[k]) for k in m)
    put(output,dict(checkpoints=["horizon/wide/1536","horizon/wideShort/1536"],
                    config_difference=changed,initial_tensor_count=len(m),exact_initial_weights=True,
                    seed=left["seed"],parent=left["init"],rounds=left["rounds"],gamma=left["gamma"],
                    configuration_sha256=[sha(p) for p in path]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--horizon-proof",type=Path)
    a=p.parse_args()
    extract(a.folder,a.output)
    if a.horizon_proof:
        horizon_match(a.horizon_proof)
