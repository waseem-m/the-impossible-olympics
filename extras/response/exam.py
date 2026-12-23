"""Frozen student deployment on unseen opponent pairs and forward reuse of measured outcomes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from response import games as g, learn as m
from response.pilot import NAMES, read, write
from practice import sha

DEST = g.PUBLIC/"results"
B = 24000
TICK = g.e.t.HZ
FEATURES = ("metres","alive","recovery")
PAIRS = g.SEEDS[1]


def constants(tr):
    train = tr["metres"]
    return [int(d.mean(axis=0).argmax()) for d in train]


def chosen(data,x,arrays,fixed):
    """Expand constant and learned decisions in the order of the original attack assignments."""
    out = {}
    for i,test in enumerate(NAMES):
        distance = data["metres"][i]
        n = len(distance)
        for j,t in enumerate(g.e.LAGS):
            out[test,"control",f"wait-{t/TICK:.1f}"] = np.full((1,n),j)
        out[test,"hindsight","maximum"] = distance.argmax(-1)[None,:]
        prediction = m.decisions(arrays,x[i])
        for k,source in enumerate(NAMES):
            out[test,source,"training-constant"] = np.full((1,n),fixed[k])
            for method in m.TYPES:
                ids = [m.ORDER.index((source,method,seed)) for seed in m.SEEDS]
                out[test,source,method] = prediction[ids]
    return out


def results(data,decisions):
    aggregate = {}
    report,parts,frequencies = [],[],[]
    for (test,source,method),indices in decisions.items():
        i = NAMES.index(test)
        n = indices.shape[-1]
        selected = {q:data[q][i,np.arange(n),indices] for q in FEATURES}
        reached = data["lag"][i,:,0]>=0
        aggregate[test,source,method] = selected
        v = dict(exam=test,practice=source,method=method)
        for lag,t in enumerate(g.e.LAGS):
            count = int((indices[:,reached]==lag).sum())
            frequencies.append(dict(**v,delay=t/TICK,n=count,total=int(reached.sum())*len(indices)))
        baseline = data["metres"][i,:,0]
        extra = selected["metres"]-baseline
        report.append(dict(**v,starts=n,fits=len(indices) if method in m.TYPES else 0,
                           **{q:a.mean() for q,a in selected.items()},gain=extra.mean(),
                           better=(extra>0.).mean(),equal=(extra==0.).mean(),worse=(extra<0.).mean()))
        for j in range(len(indices)):
            parts.append(dict(**v,seed=m.SEEDS[j] if method in m.TYPES else "",
                              **{q:a[j].mean() for q,a in selected.items()}))
    return aggregate,{"measures":report,"by-seed":parts,"decisions":frequencies}


def grouping(plan):
    idx = np.asarray([[[i for i,(family,s,k) in enumerate(plan) if family==f and seed==s]
                       for f in g.e.OPPONENTS] for seed in PAIRS])
    assert idx.shape==(6,2,40)
    np.testing.assert_array_equal(np.sort(idx.ravel()),np.arange(len(plan)))
    return idx


def bootstrap(delta,idx,draws=B):
    """Each resampled rival pair gets two balanced, independently resampled lists of starts."""
    ntests,nfit,n = delta.shape
    assert idx.size==n and nfit==len(m.SEEDS)
    rng = np.random.default_rng(57040)
    answers = []
    for start in range(0,draws,128):
        size = min(128,draws-start)
        pairs = rng.integers(0,len(PAIRS),size=(size,len(PAIRS)))
        keys = rng.integers(0,40,size=(size,6,2,40))
        fits = rng.integers(0,nfit,size=(size,nfit))
        rows = idx[pairs[:,:,None,None],np.arange(2)[None,None,:,None],keys].reshape(size,n)
        weights = (fits[:,:,None]==np.arange(nfit)[None,None,:]).mean(1)
        means = np.einsum("sfn,bf->bsn",delta,weights,optimize=False)
        score = np.take_along_axis(means,rows[:,None,:],axis=-1).mean(-1)
        answers.append(score)
    return np.concatenate(answers)


def comparisons(values,plan):
    student = values["responsive","responsive","soft"]
    opponents = (("responsive","training-constant"),("permuted","soft"),("responsive","expected"))
    idx = grouping(plan)
    changes,by_pair = [],[]
    for source,mode in opponents:
        diff = student["metres"]-values["responsive",source,mode]["metres"]
        changes.append(diff)
        for j,s in enumerate(PAIRS):
            pairs = diff[:,idx[j]]
            by_pair.append(dict(opponent_pair=s,control_source=source,control=mode,metres=pairs.mean(),
                                parent=pairs[:,0].mean(),feedback=pairs[:,1].mean()))
    delta = np.stack(changes)
    draws = bootstrap(delta,idx)
    bounds = np.quantile(draws,[1/120,119/120],axis=0)
    main = []
    for j,(source,mode) in enumerate(opponents):
        rivals = values["responsive",source,mode]
        shuffled = values["permuted","responsive","soft"]["metres"]-values["permuted",source,mode]["metres"]
        main.append(dict(control_source=source,control=mode,gain=delta[j].mean(),
                         low=bounds[0,j],high=bounds[1,j],shuffled=shuffled.mean(),
                         survival_points=100*(student["alive"]-rivals["alive"]).mean(),
                         recovery=(student["recovery"]-rivals["recovery"]).mean()))
    return {"contrasts":main,"by-opponent":by_pair}


def film(values,plan):
    ids = np.asarray([v[2] for v in plan])
    first = values["responsive","responsive","soft"]["metres"][0]
    diff = first-values["responsive","control","wait-0.0"]["metres"][0]
    win = next((j for j,v in enumerate(diff) if v>=8.),int(np.argmax(diff)))
    loss = next((j for j,v in enumerate(diff) if v<=-8. and j!=win),
                int(np.argmin(np.where(np.arange(len(ids))==win,np.inf,diff))))
    return [dict(key=int(ids[j]),seed=m.SEEDS[0],opponent=plan[j][0],rival=plan[j][1],
                 gain=diff[j]) for j in (win,loss)]


def provenance():
    return dict(exams=sha(g.PUBLIC/"exam/receipt.json"),policies=sha(m.OUTPUT/"receipt.json"),
                method=sha(Path(__file__)))


def equal(rows,src):
    reference = read(src)
    assert len(rows)==len(reference)
    for r,v in zip(rows,reference,strict=True):
        assert list(r)==list(v)
        for k in r:
            if isinstance(r[k],(np.floating,float)):
                np.testing.assert_allclose(r[k],float(v[k]),rtol=0,atol=1e-12)
            else:
                assert str(r[k])==v[k]


def audit(dest,build):
    arrays = m.restore()
    _,school = g.inspect("school")
    inputs,data = g.inspect("exam")
    plan,_ = g.design("exam")
    fixed = constants(school)
    decisions = chosen(data,inputs,arrays,fixed)
    summary,rows = results(data,decisions)
    rows.update(comparisons(summary,plan))
    rows["film"] = film(summary,plan)
    info = dict(sources=provenance(),fits=len(m.ORDER),delays=[g.e.LAGS[j]/TICK for j in fixed],
                exam=len(plan),draws=B)
    if build:
        dest.mkdir(parents=True,exist_ok=False)
        for name,records in rows.items():
            write(dest/f"{name}.csv",records)
        with (dest/"choices.npz").open("xb") as f:
            np.savez_compressed(f,**{"/".join(k):v.astype(np.uint8) for k,v in decisions.items()})
        (dest/"receipt.json").write_text(json.dumps(dict(info=info,
            files={p.name:sha(p) for p in sorted(dest.iterdir())}),indent=2)+"\n")
    proof = json.loads((dest/"receipt.json").read_text())
    assert proof["info"]==info
    assert all(sha(dest/k)==h for k,h in proof["files"].items())
    for name,records in rows.items():
        equal(records,dest/f"{name}.csv")
    with np.load(dest/"choices.npz",allow_pickle=False) as z:
        assert len(z.files)==len(decisions)
        for k,v in decisions.items():
            np.testing.assert_array_equal(v,z["/".join(k)])
    print("Training choices in seconds",info["delays"])
    print((dest/"contrasts.csv").read_text())


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--dest",type=Path,default=DEST)
    a.add_argument("--write",action="store_true")
    args = a.parse_args()
    audit(args.dest,args.write)
