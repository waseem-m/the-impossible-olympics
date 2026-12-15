"""Check that a restricted continuation leaves other worlds' actor function intact."""
from pathlib import Path
import argparse
import json
import torch
import numpy as np
from multiprocessing import get_context
from ledger import designs
from running import EVENTS,WORLDS,worlds
from practice import OUT,world_inputs,environment,actor,origin,sha,save
from measure import export


def check(case):
    name,cfg=case
    path=OUT/name
    assert (path/"done.json").exists()
    init=path/"0.pt"
    ref=torch.load(init,map_location="cpu",weights_only=True)
    active=list(world_inputs(cfg))
    kept=sorted(set(range(83))-set(active))
    aname="mlp_extractor.policy_net.0.weight"
    src=torch.load(origin(cfg["init"]),map_location="cpu",weights_only=True)
    new_width=src[aname].shape[1]!=83
    for checkpoint in sorted(path.glob("*.pt")):
        current=torch.load(checkpoint,map_location="cpu",weights_only=True)
        for k,v in ref.items():
            if not k.startswith(("mlp_extractor.policy_net.","action_net.")):
                continue
            a,b=v,current[k]
            if not new_width:
                assert torch.equal(src[k],a)
            if k==aname:
                a,b=a[:,kept],b[:,kept]
            assert torch.equal(a,b),(name,k,checkpoint)
    final=path/f'{cfg["rounds"]}.pt'
    delta=float(torch.norm(ref[aname]-torch.load(final,weights_only=True)[aname]))
    assert delta>0
    a,b=actor(init),actor(final)
    e=environment(cfg)
    verified=[]
    for event in EVENTS:
        if any(WORLDS[k] in cfg["only_worlds"] for _,k in worlds(event,2500)):
            continue
        for key in range(92061,92065):
            o,_=e.reset(options=dict(key=key,event=event))
            while True:
                assert not np.any(o[active])
                u=a(o)
                np.testing.assert_array_equal(u,b(o))
                o,_,end,_,_=e.step(u)
                if end:
                    break
            verified.append(dict(name=name,event=event,key=key,commands=e.t,changed=delta,
                                 exposed=','.join(cfg["only_worlds"]),coefficients=len(active),
                                 expanded=int(new_width),sha256=sha(final)))
    e.close()
    return verified


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    a.dest.mkdir(parents=True,exist_ok=False)
    jobs=[(n,c) for n,c in designs() if c.get("only_worlds")]
    with get_context("fork").Pool(a.j) as pool:
        rows=[r for group in pool.map(check,jobs) for r in group]
    data=a.dest/"checks.csv"
    export(data,rows)
    print(len(rows),"unaffected episodes")
    save(a.dest/"done.json",dict(episodes=len(rows),sha256=sha(data),commands=sum(r["commands"] for r in rows)))

