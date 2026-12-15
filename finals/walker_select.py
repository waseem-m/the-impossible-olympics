"""Validate once per candidate, lock the test list, then export one three-stage classroom policy."""
from pathlib import Path
import argparse
import shutil

import numpy as np
import torch as th
from batch import read, records, write_json
from walker_trials import shortlist, test_group, checkpoint, order
from walk import BASE, SHORT, VALID, TEST, ROOT
from protocol import digest
from results import table

SECOND=tuple(range(82501,82601))
REFERENCES=(("upright",512),("alternating",832),("shared",256),("noise1",64),("noise2",32))
FAMILIES=("scale","step","stability","repeat","windows","upright3")
ROSTER=ROOT/"live"/"roster"
FREEZE=BASE/"selected.json"


def expand(r):
    return {k:(v if k=="name" else int(v) if k=="round" else float(v) if v!="" else "") for k,v in r.items()}


def key(r):
    return order(r)+(r["name"],)


def identify(r):
    return (r["name"],int(r["round"]))


def advance(family):
    rows=sorted(map(expand,records(BASE/("validate_"+family)/"summary.csv")),key=key)
    unique={}
    for r in rows:
        unique.setdefault(r["name"],r)
    assert len(unique)*2==len(rows)
    return [identify(r) for r in list(unique.values())[:4 if family=="repeat" else 2]]


def validate(families,n):
    groups={k:advance(k) for k in families}
    choices=[i for group in groups.values() for i in group]
    assert len(choices)==len(set(choices))
    controls=[("scale/63022_1_1",1024),("alternating",832)]
    panel=list(dict.fromkeys(choices+controls))
    stats=test_group(panel,SECOND,BASE/"confirmation",workers=n)
    ranked=sorted([r for r in stats if identify(r) in choices],key=key)
    best=identify(ranked[0])
    champions={family:next(identify(r) for r in ranked if identify(r) in members)
               for family,members in groups.items()}
    tests=list(dict.fromkeys([*REFERENCES,best,*champions.values(),*groups["repeat"]]))
    report=dict(validation=groups,chosen=best,leaders=champions,test=tests,
                keys=list(TEST),measurements=digest(BASE/"confirmation"/"results.csv"),
                models=[digest(checkpoint(*item)[0]) for item in tests])
    write_json(FREEZE,report)
    print("Locked",best,"against",len(tests)-1,"other policies",flush=True)


def verify():
    spec=read(FREEZE)
    assert spec["keys"]==list(TEST)
    assert not (set(TEST)&(set(SECOND)|set(SHORT)|set(VALID)))
    assert spec["measurements"]==digest(BASE/"confirmation"/"results.csv")
    assert [digest(checkpoint(*item)[0]) for item in spec["test"]]==spec["models"]
    return spec


def export():
    spec=verify()
    name,epoch=spec["chosen"]
    path,cfg=checkpoint(name,epoch)
    prior=cfg.get("prior",0)
    if prior:
        initial=ROOT/"live/development20/walker1/0.pt" if cfg["parent"]=="alternating" else checkpoint(cfg["parent"],0)[0]
        middle=ROOT/cfg["init"]
        zero=th.load(path.parent/"0.pt",weights_only=True)
        parent=th.load(middle,weights_only=True)
        assert all(th.equal(t,parent[k]) for k,t in zero.items())
        steps=[0,prior,prior+epoch]
    else:
        initial=path.parent/"0.pt"
        choices=[int(f.stem) for f in path.parent.glob("*.pt") if f.stem.isnumeric() and 0<int(f.stem)<epoch]
        middle_i=min(choices,key=lambda i:(abs(i-epoch/2),i))
        middle=path.parent/f"{middle_i}.pt"
        steps=[0,middle_i,epoch]
    ROSTER.mkdir(exist_ok=True)
    hashes={}
    for i,w in enumerate([initial,middle,path]):
        dest=ROSTER/f"walker-{i}.pt"
        if not dest.exists():
            shutil.copyfile(w,dest)
        assert digest(w)==digest(dest)
        hashes[dest.name]=digest(w)
    write_json(ROSTER/"walker.json",dict(source=name,round=epoch,cfg=cfg,steps=[i*2048 for i in steps],
                                         hashes=hashes,selection=digest(FREEZE)))


def test(n):
    spec=verify()
    tested=test_group(list(map(tuple,spec["test"])),TEST,BASE/"test",workers=n)
    for row in tested:
        row["classroom"]=int(identify(row)==tuple(spec["chosen"]))
    table("walker_test",tested)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("shortlist","confirm","test","export"))
    a.add_argument("families",nargs="*",default=FAMILIES)
    a.add_argument("-j",type=int,default=5)
    args=a.parse_args()
    if args.stage=="shortlist":
        for name in args.families:
            shortlist(name,workers=args.j)
    elif args.stage=="confirm":
        assert set(FAMILIES).issubset(args.families)
        validate(args.families,args.j)
    elif args.stage=="test":
        test(args.j)
    else:
        export()


if __name__=="__main__":
    main()
