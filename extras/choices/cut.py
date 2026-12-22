"""How far can we improve a policy using a single threshold on its announcement probability?"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from choices import both, core as c, outcomes, refine, second as s
from rival import archive as ar


GRID = (.5,.35,.65,.2,.8,.1,.9,.05,.95,.01,.99)
METHODS = ("parent","extra320","reached","exact")
DEST = s.HERE/"evidence/cut"


def sources():
    return {f.name:c.sha(f) for f in (
        s.HERE/"CUT.md",Path(__file__),Path(c.__file__),Path(s.__file__),
        Path(outcomes.__file__),ar.ARCHIVE/"leg-practice.npz",s.SOURCE/"selection.json")}


def actors():
    _,all_actors = outcomes.actors(s.SOURCE,False)
    return {k:all_actors[k] for k in METHODS}


def choose(prob,live,threshold):
    bits = (prob>threshold) & live
    no = np.ones_like(bits[:,:,:1])
    return np.concatenate((bits,no),-1).argmax(-1)


def distance(picks,table):
    return table.costs[np.arange(len(table.keys)),picks]


def decisions(weights,table):
    x,a,_ = table.tensors(["state"]*len(refine.SEEDS),"cpu")
    l = c.logits(weights,x).double()
    p = l.sigmoid().numpy()
    alive = a.numpy()
    baseline = choose(p,alive,.5)
    np.testing.assert_array_equal(baseline,c.select(l,a).numpy())
    law = c.law(l,a).numpy()
    np.testing.assert_allclose(law.sum(-1),1.,atol=1.e-14,rtol=1.e-14)
    return p,alive,law


def freeze(weights,write):
    """Training block only. Break ties by the registered grid order."""
    table = c.read(ar.ARCHIVE/"leg-practice.npz",c.PRACTICE)
    scores,selected = [],{}
    for name,w in weights.items():
        p,a,_ = decisions(w,table)
        avg = []
        for threshold in GRID:
            metres = distance(choose(p,a,threshold),table).mean()
            scores.append(dict(method=name,threshold=threshold,metres=metres))
            avg.append(metres)
        selected[name] = GRID[int(np.argmin(avg))]
    path = DEST/"fit"
    if write:
        path.mkdir(parents=True,exist_ok=False)
        refine.write(path/"practice.csv",scores)
        both.manifest(path,dict(versions=sources(),values=c.sha(path/"practice.csv"),choices=selected))
    lock = outcomes.load(path/"receipt.json")
    assert lock == dict(versions=sources(),values=c.sha(path/"practice.csv"),choices=selected)
    assert refine.read_rows(path/"practice.csv")==[{k:str(v) for k,v in r.items()} for r in scores]
    return selected


def stats(weights,selected,table,label,original):
    details,means,diffs = [],[],[]
    scores = {}
    for name,w in weights.items():
        p,active,law = decisions(w,table)
        entropy = -(law*np.log(np.maximum(law,1e-300))).sum(-1)
        raw = choose(p,active,.5)
        if original is not None:
            np.testing.assert_array_equal(raw,original["leg/"+name])
        for which,t in (("raw",.5),("tuned",selected[name])):
            j = choose(p,active,t)
            x = distance(j,table)
            assert j.shape==(12,len(table.keys))
            scores[name,which] = x
            exact = np.take_along_axis(law,j[:,:,None],axis=2).squeeze(2)
            shuffled = table.costs.mean(0)[j]
            cols = dict(metres=x,clock_s=c.GRID[j]/125,changed=(j!=raw),shuffled=shuffled,
                        matching=shuffled-x,entropy=entropy,probability=exact)
            tag = dict(block=label,method=name,rule=which,threshold=t)
            for i,seed in enumerate(refine.SEEDS):
                details.append(dict(**tag,seed=seed,**{k:v[i].mean() for k,v in cols.items()}))
            means.append(dict(**tag,**{k:v.mean() for k,v in cols.items()}))
    for rival in METHODS:
        if rival=="reached":
            continue
        d = scores[rival,"tuned"]-scores["reached","tuned"]
        before = scores[rival,"raw"]-scores["reached","raw"]
        diffs.append(dict(block=label,control=rival,raw=before.mean(),tuned=d.mean(),
                          positive=int((d.mean(1)>0).sum()),negative=int((d.mean(1)<0).sum()),
                          smallest=d.mean(1).min(),largest=d.mean(1).max()))
    return {"by_seed":details,"scores":means,"effects":diffs}


def write_block(folder,results,source):
    for name,rows in results.items():
        refine.write(folder/f"{name}.csv",rows)
    both.manifest(folder, dict(source=c.sha(source),locked=c.sha(DEST/"fit/receipt.json"),
                               data={p.name:c.sha(p) for p in sorted(folder.iterdir())}))


def report(block,weights,selected,write):
    folder = DEST/block
    original = None
    if block=="repeat":
        source = both.ROOT/"field"
        table = both.grid(source,"leg")[0]
    else:
        source = s.HERE/"evidence/field"
        table = outcomes.field(source,"leg",False).table
        with np.load(s.HERE/"evidence/summary/assignments.npz",allow_pickle=False) as z:
            original = dict(z)
    results = stats(weights,selected,table,block,original)
    if write:
        folder.mkdir(exist_ok=False)
        write_block(folder,results,source/"leg.json")
    with TemporaryDirectory() as tmp:
        write_block(Path(tmp),results,source/"leg.json")
        for p in Path(tmp).iterdir():
            assert p.read_bytes() == (folder/p.name).read_bytes(),p.name
    print((folder/"effects.csv").read_text())


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("block",choices=("fit","exam","repeat"))
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    group = actors()
    selected = freeze(group,args.write and args.block=="fit")
    print(selected)
    if args.block!="fit":
        report(args.block,group,selected,args.write)
