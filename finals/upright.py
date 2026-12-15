"""Test a stronger incentive to stay upright after the same learned gait."""
import argparse
from batch import read
from walk import execute, BASE
from stability import branches
from walker_trials import shortlist, candidates
from results import table
import torch as th


def treatments():
    return [(name.replace("stability/","upright3/"),dict(cfg,survival=3.))
            for name,cfg in branches() if name.startswith("stability/scaled_")]


def compare():
    all_rows=candidates("stability")+candidates("upright3")
    items=[]
    for name,cfg in treatments():
        control=name.replace("upright3/","stability/")
        base=read(BASE/control/"config.json")
        test=read(BASE/name/"config.json")
        assert test["cfg"]==dict(base["cfg"],survival=3.)
        assert test["init"]==base["init"] and base["args"]==test["args"]
        original=th.load(BASE/control/"0.pt",weights_only=True)
        for k,v in th.load(BASE/name/"0.pt",weights_only=True).items():
            assert th.equal(v,original[k])
        for i,path in enumerate((control,name)):
            last=next(r for r in all_rows if r["name"]==path and r["round"]==512)
            items.append(dict(bonus=1 if i==0 else 3,rate=cfg["lr"],**last))
    return table("late_upright",items)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-j",type=int,default=3)
    args=cli.parse_args()
    execute(treatments(),args.j)
    compare()
    shortlist("upright3",workers=args.j)
