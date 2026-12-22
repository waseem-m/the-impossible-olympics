"""Frozen assignments on the sibling experiment's own *new* development races.

Deterministic, integrated stochastic and practice-calibrated values are distinct.
Every runner receives its original warning. There is no conditioning on survival.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from choices import (access, candidates, combine, core as c, lock, refine as r,
                     repeated, recheck)
from rival import track

HERE = Path(__file__).parent
PUBLIC = HERE/"evidence"
ALPHA = 1/120
DRAWS = 24000
REFS = ("parent","extra320","exact")
ALL = (*lock.METHODS,"fixed","hindsight-clock","oracle")


def load(path):
    return json.loads(path.read_text())


def actors(folder,tiny):
    info = load(folder/"selection.json")
    assert info["logic"] == c.sha(Path(lock.__file__))
    assert info["training"] == candidates.registration() and info["tiny"]==tiny
    seeds = r.SEEDS[:1] if tiny else r.SEEDS
    assert tuple(info["seeds"])==seeds and tuple(info["methods"])==lock.METHODS
    assert set(info["files"])=={"costs.csv","practice.csv","actors.npz"}
    for file,h in info["files"].items():
        assert c.sha(folder/file)==h
    prior = r.read_rows(folder/"practice.csv")
    assert len(prior) == len(seeds)*len(lock.METHODS)
    trained = {}
    with np.load(folder/"actors.npz",allow_pickle=False) as data:
        assert len(data.files)==7*len(lock.METHODS)
        for label in lock.METHODS:
            scores = [m for m in prior if m["method"]==label]
            assert [int(z["seed"]) for z in scores]==list(seeds)
            assert all(z["mode"]==lock.inputs(label) for z in scores)
            assert np.mean([float(z["metres"]) for z in scores])==info["practice"][label]
            temps = combine.TEMPS
            means = np.mean([[float(z[f"at_{t:g}"]) for t in temps] for z in scores],axis=0)
            assert info["temperature"][label]==temps[means.argmin()]
            shape = [(32,27),(32,),(32,32),(32,),(2,32),(2,)]
            w = [torch.from_numpy(data[f"{label}/{i}"]) for i in range(6)]
            for p,q in zip(w,shape,strict=True):
                assert p.shape==(len(seeds),*q) and p.dtype==torch.float32 and torch.isfinite(p).all()
            assert data[label+"/actions"].shape==(len(seeds),len(c.PRACTICE))
            trained[label] = w
    return info,trained


@dataclass
class Trials:
    table: c.Races
    outcomes: np.ndarray
    proof: np.ndarray
    info: dict


def field(folder,name,tiny):
    keys = (repeated.DEV if tiny else repeated.KEYS)[name]
    path = folder/(name+".npz")
    receipt = load(path.with_suffix(".json"))
    assert receipt["digest"]==c.sha(path)
    assert receipt["engine"]==access.REQUIRED and receipt["source"]==c.sha(Path(repeated.__file__))
    assert receipt["protocol"]==c.sha(repeated.PROTOCOL) and receipt["keys"]==list(keys)
    assert receipt["name"]==name and receipt["count"]==21*len(keys)
    table = c.read(path,keys)
    with np.load(path,allow_pickle=False) as data:
        assert str(data["runner"])==receipt["actor"]==track.entrant(name)["sha256"]
        assert str(data["body"])==receipt["body"]==c.sha(track.WALK_XML)
        z = data["result"]
        proof = data["proof"]
    assert z.shape==(len(keys),21,11) and proof.shape==z.shape[:2]
    assert np.all(np.char.str_len(proof)==64)
    assert receipt["total_steps"]==z[:,:,2].sum()
    assert np.all((z[:,:,1]==0)|(z[:,:,1]==1))
    assert np.all(z[:,:,2][z[:,:,1]==1]==track.END)
    assert np.array_equal(z[:,:,9],z[:,:,3]>0)
    b = track.TIMES + track.DELAY + track.DURATION
    assert np.array_equal(z[:,:,10],(z[:,:,2]>b)|((z[:,:,2]==b)&(z[:,:,1]==1)))
    assert set(keys).isdisjoint(c.PRACTICE) and set(keys).isdisjoint(c.SCHOOL)
    return Trials(table,z,proof,receipt)


def bootstrap(gaps,draws=DRAWS,seed=751220):
    """Independently draw training seeds and race starts. Pair all methods in each draw."""
    gaps = np.stack(gaps,axis=0).astype(np.float64)
    k,s,n = gaps.shape
    assert np.all(np.isfinite(gaps))
    rng = np.random.default_rng(seed)
    stats = np.empty((draws,k))
    combined = gaps.reshape(k*s,n)
    for start in range(0,draws,256):
        size = min(draws-start,256)
        a = rng.multinomial(s,np.full(s,1/s),size=size)
        b = rng.multinomial(n,np.full(n,1/n),size=size)
        part = (b @ combined.T).reshape(size,k,s)
        stats[start:start+size] = (part*a[:,None,:]).sum(2)/(s*n)
    return stats


def primary(values,draws=DRAWS):
    gaps = [values[ref]-values["reached"] for ref in REFS]
    intervals = np.quantile(bootstrap(gaps,draws),[ALPHA,1-ALPHA],axis=0)
    rows = []
    for j,(ref,gap) in enumerate(zip(REFS,gaps,strict=True)):
        n,m = gap.shape
        low,high = intervals[:,j]
        rows.append(dict(reference=ref,student="reached",seeds=n,starts=m,draws=draws,
                         benefit=gap.mean(),lower=low,upper=high,
                         first_four=gap[:4].mean(),other_eight=gap[4:].mean() if n>4 else None,
                         verdict="gain" if low>0 else "loss" if high<0 else "uncertain"))
    return rows


def times(label,params,info,table):
    """Return chosen indices and two integrated expected distances for every parent × reset."""
    n,k = len(info["seeds"]),len(table.keys)
    if label not in lock.METHODS:
        if label=="oracle":
            legal = np.column_stack((table.active,np.ones(k,dtype=bool)))
            picks = np.where(legal,table.costs,np.inf).argmin(1)
        elif label=="hindsight-clock":
            picks = np.full(k,table.costs.mean(0).argmin())
        else:
            assert label=="fixed"
            picks = np.full(k,info["fixed"])
        picks = np.tile(picks,(n,1))
        v = table.costs[np.arange(k),picks]
        return picks,v,v
    temp = info["temperature"][label]
    w = params[label]
    x,alive,_ = table.tensors([lock.inputs(label)]*n,"cpu")
    logits = c.logits(w,x).double()
    assert torch.isfinite(logits).all() and temp>0.
    picks = c.select(logits,alive).numpy()
    expected = []
    for t in (1.,temp):
        z = logits/t
        np.testing.assert_array_equal(picks,c.select(z,alive).numpy())
        mass = c.law(z,alive).numpy()
        np.testing.assert_allclose(mass.sum(-1),1.,rtol=1e-12)
        expected.append((mass*table.costs).sum(-1))
    # Independent softmax, plain linear layers and explicit survival loop.
    for j in range(n):
        d,v = recheck.independently([q[j] for q in w],x[j],table.active,table.costs)
        np.testing.assert_array_equal(d,picks[j])
        np.testing.assert_allclose(v,expected[0][j],atol=3.e-5,rtol=1.e-6)
    return picks,*expected


def compare(a,b):
    """The rival wants smaller distances. Distinguish identical timing and identical score."""
    delta = b-a
    return dict(win=int((delta>0.).sum()),tie=int((delta==0.).sum()),loss=int((delta<0.).sum()),
                benefit=delta.mean())


def scores(trial,name,info,params):
    seeds = info["seeds"]
    info = dict(info,fixed=info["clocks"][name])
    q = trial.table
    n = len(q.keys)
    rows,counts,scores,games,indices,values,choices = [],[],[],[],{},{},{}
    for label in ALL:
        idx,v,cal = times(label,params,info,q)
        choices[label] = idx
        solved = trial.outcomes[np.arange(n),idx]
        indices[name+"/"+label] = idx.astype(np.uint8)
        x = solved[:,:,0]
        values[label] = x
        reused = q.costs.mean(0)[idx]  # exact expectation under uniform reassignment within seed
        block = []
        for i,s in enumerate(seeds):
            z = solved[i]
            bins = np.bincount(idx[i],minlength=21)
            assert bins.sum()==n
            np.testing.assert_allclose(reused[i].mean(),(q.costs @ (bins/n)).mean(),rtol=1e-12)
            desc = dict(metres=x[i].mean(),survive=z[:,1].mean(),recovery=z[:,4].mean(),
                        announced=z[:,8].mean(),exposed=z[:,9].mean(),restored=z[:,10].mean(),
                        weak_s=z[:,3].mean()/125,expected=v[i].mean(),calibrated=cal[i].mean(),
                        shuffled=reused[i].mean(),matching=reused[i].mean()-x[i].mean())
            rows.append(dict(runner=name,method=label,seed=s,starts=n,**desc))
            block.append(desc)
            counts.append(dict(runner=name,method=label,seed=s,
                               **{f"t_{t/125:.1f}":m for t,m in zip(track.TIMES,bins,strict=True)}))
        scores.append(dict(runner=name,method=label,temperature=info["temperature"].get(label),
                           **{k:np.mean([r[k] for r in block]) for k in block[0]}))
    for a in ("reached","bridge","exact","extra320","winner","parent"):
        for b in ALL:
            if a==b:
                continue
            games.append(dict(runner=name,student=a,reference=b,n=values[a].size,
                              same=int((choices[a]==choices[b]).sum()),**compare(values[a],values[b])))
    assert all(np.all(values["oracle"]<=y) for y in values.values())
    return dict(seeds=rows,counts=counts,summary=scores,games=games),values,indices


def run(locked,field_dir,target,write=False,tiny=False):
    info,params = actors(locked,tiny)
    book,indices,proofs = {},{},{}
    for name in repeated.KEYS:
        trials = field(field_dir,name,tiny)
        tables,values,idx = scores(trials,name,info,params)
        indices.update(idx)
        proofs[name] = trials.info["digest"]
        for key,table in tables.items():
            book.setdefault(key,[]).extend(table)
        if name=="leg":
            book["primary"] = primary(values,draws=250 if tiny else DRAWS)
        for row in tables["summary"]:
            print(name,row["method"],round(row["metres"],4),round(row["expected"],4),flush=True)
    if write:
        target.mkdir(parents=True,exist_ok=False)
        with (target/"assignments.npz").open("xb") as f:
            np.savez_compressed(f,**indices)
    with np.load(target/"assignments.npz",allow_pickle=False) as z:
        assert set(z.files)==set(indices)
        for tag,w in indices.items():
            np.testing.assert_array_equal(z[tag],w)
    with TemporaryDirectory() as tmp:
        for name,table in book.items():
            safe = [{k:round(float(v),9) if isinstance(v,(float,np.floating)) else v
                     for k,v in r.items()} for r in table]
            path = Path(tmp)/(name+".csv")
            r.write(path,safe)
            dest = target/path.name
            if write:
                dest.write_bytes(path.read_bytes())
            assert path.read_bytes()==dest.read_bytes(),name
    link = dict(source=c.sha(Path(__file__)),locked=c.sha(locked/"selection.json"),
                data=proofs,tiny=tiny,files={p.name:c.sha(p) for p in sorted(target.iterdir())
                                            if p.suffix in (".npz",".csv")})
    if write:
        (target/"proof.json").write_text(json.dumps(link,indent=2)+"\n")
    assert link==load(target/"proof.json")
    for row in book["primary"]:
        print(row,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("locked",type=Path)
    p.add_argument("field",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--tiny",action="store_true")
    args = p.parse_args()
    run(args.locked,args.field,args.output,args.write,args.tiny)
