"""Audit the frozen actor function before a landing and at the nominal 40 cm reading."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from practice import OUT,actor,environment,sha,save
from measure import export
from ledger import designs


def check(job,keys):
    name,cfg=job
    folder=OUT/name
    final=folder/f'{cfg["rounds"]}.pt'
    assert (folder/"done.json").exists()
    frozen=environment(cfg).reference_width if cfg.get("fixed_reference") else 18 if cfg.get("fixed_flat") else 77
    if cfg.get("fixed_preview"):
        frozen=environment(cfg).before_width
    state=torch.load(folder/"0.pt",map_location="cpu",weights_only=True)
    delta=[]
    for file in folder.glob("*.pt"):
        new=torch.load(file,map_location="cpu",weights_only=True)
        for k,v in state.items():
            if not k.startswith(("mlp_extractor.policy_net.","action_net.")):
                continue
            a,b=v,new[k]
            if k=="mlp_extractor.policy_net.0.weight":
                delta.append(float(torch.norm(a[:,frozen:]-b[:,frozen:])))
                a,b=a[:,:frozen],b[:,:frozen]
            assert torch.equal(a,b),(file,k)
    assert max(delta)>0.
    arms=0
    calls=0
    if not cfg.get("range_only"):
        initial,policy=actor(folder/"0.pt"),actor(final)
        runner=environment(cfg)
        for key in keys:
            o,_=runner.reset(options=dict(key=key,first=.40,height="high"))
            for t in range(runner.limit):
                if cfg.get("fixed_preview"):
                    if runner.bars[0][0]-runner.x<runner.preview_extent:
                        break
                elif cfg.get("fixed_reference"):
                    if runner.next>0 and runner.bars[1][0]-runner.x<3.6:
                        break
                elif cfg.get("fixed_landing"):
                    if runner.next>0:
                        break
                elif runner.bars[0][0]-runner.x<3.6:
                    break
                assert not np.any(o[frozen:])
                u=policy(o)
                np.testing.assert_array_equal(initial(o),u)
                o,_,done,_,_=runner.step(u)
                calls+=1
                if done:
                    break
            arms+=1
        runner.close()
    return dict(name=name,sha256=sha(final),fixed_inputs=frozen,peak_change=max(delta),
                trials=arms,exact_actions=calls,constant=int(bool(cfg.get("range_only"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("names",nargs="*")
    p.add_argument("-n",type=int,default=12)
    a=p.parse_args()
    assert 0<a.n<=100
    jobs=[(k,c) for k,c in designs() if any(c.get(t) for t in ("fixed_landing","fixed_reference","fixed_flat","fixed_preview"))]
    if a.names:
        jobs=[j for j in jobs if j[0] in a.names]
        assert len(jobs)==len(a.names)
    a.folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    for item in jobs:
        row=check(item,range(92061,92061+a.n))
        print(row["name"],row["exact_actions"],"identical actions in the reference test",flush=True)
        rows.append(row)
    export(a.folder/"checks.csv",rows)
    save(a.folder/"saved.json",dict(models=len(rows),actions=sum(r["exact_actions"] for r in rows),
                                    digest=sha(a.folder/"checks.csv")))
