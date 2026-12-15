"""Recreate sampled on-policy data with the current source. No gradient updates."""
import argparse
from tempfile import TemporaryDirectory
from multiprocessing import get_context
import json
from pathlib import Path
import torch
from ledger import designs
from practice import OUT,ROOT,sha,save,train
from measure import export


def replay(job):
    name,cfg=job
    source=OUT/name
    original=json.loads((source/"config.json").read_text())
    assert original["cfg"]==cfg
    with TemporaryDirectory() as tmp:
        test=Path(tmp)
        train(job,archive=test,first_only=True)
        obj=test/name
        logs=json.loads((obj/"config.json").read_text())
        f=json.loads((source/"first.json").read_text())
        g=json.loads((obj/"first.json").read_text())
        equal={name:1*int(v==g.get(name)) for name,v in f.items()}
        a,b=[torch.load(p/"0.pt",map_location="cpu",weights_only=True) for p in (source,obj)]
        assert a.keys()==b.keys()
        return dict(name=name,task=cfg["task"],parent=int(logs["parent"]==original["parent"]),
                    same_args=int(logs["args"]==original["args"]),
                    weights=int(all(torch.equal(a[k],b[k]) for k in a)),**equal)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="*",help="Names from the training designs, by default all")
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    items=dict(designs())
    names=a.names or list(items)
    assert len(names)==len(set(names))
    a.out.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(a.j) as pool:
        rr=list(pool.imap(replay,[(name,items[name]) for name in names]))
    export(a.out/"rollouts.csv",rr)
    failures=[r["name"] for r in rr if not all(r.values())]
    save(a.out/"result.json",dict(attempts=len(rr),differences=failures,sha256=sha(a.out/"rollouts.csv")))
    print(len(rr),"recreated first rollouts",len(failures),"with differences",failures)
    if failures:
        raise SystemExit(1)
