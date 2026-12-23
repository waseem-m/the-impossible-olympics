"""Two withheld development blocks for frozen sparse-return students. Lower metres is better."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import numpy as np

from choices import notebook as n, both, repeated, second as s, core as c, refine, outcomes
from rival import live_test, game, evaluate


FITS = n.ROOT/"fits"
CONTROLS = ("parent", "extra320", "reached", "exact")
CONTRASTS = (("notebook","parent"), ("continued","extra320"), ("neighbour","random"))
PLAY = list(product(range(len(n.ENTRIES)), repeated.KEYS["leg"][:2]))


def inputs():
    paths = (Path(__file__), FITS/"receipt.json", Path(both.__file__), Path(repeated.__file__))
    return {str(i):c.sha(p) for i,p in enumerate(paths)}


@lru_cache(None)
def students():
    return n.validate()


def play(job):
    i,key = job
    signal,book,seed = n.ENTRIES[i]
    start = process_time()
    actor = {k:w[i].clone() for k,w in zip(refine.WEIGHTS,students(),strict=True)}
    index,trace,d,r = live_test.play("leg",key,"state",game.StopRule(actor))
    return dict(signal=signal,book=book,seed=seed,key=key,index=index,trace=trace,
                metres=d,recovery=r), process_time()-start


def live(dest, workers):
    students()
    dest.mkdir(exist_ok=False, parents=True)
    begin = monotonic()
    rows, cpu = [], 0.
    with get_context("fork").Pool(workers) as pool:
        for row,cost in pool.imap(play, PLAY, chunksize=2):
            rows.append(row)
            cpu += cost
            if len(rows)%24 == 0:
                print(len(rows), round(monotonic()-begin, 2), flush=True)
    evaluate.export(dest/"played.csv", rows)
    both.manifest(dest,dict(inputs=inputs(), workers=workers, wall=monotonic()-begin,
                           cpu=cpu, records=len(rows), sha=c.sha(dest/"played.csv")))


def compare(dest, table, y, proof, indices):
    receipt = outcomes.load(dest/"receipt.json")
    assert receipt["inputs"] == inputs() and receipt["sha"] == c.sha(dest/"played.csv")
    played = refine.read_rows(dest/"played.csv")
    assert len(played) == receipt["records"] == 192
    for row,(i,key) in zip(played,PLAY,strict=True):
        method,book,seed = n.ENTRIES[i]
        assert (row["signal"],row["book"],int(row["seed"]),int(row["key"])) == (method,book,seed,key)
        k, = np.flatnonzero(table.keys==key)
        j = indices[f"{method}-{book}"][refine.SEEDS.index(seed),k]
        assert j == int(row["index"]) and proof[k,j] == row["trace"]
        assert y[k,j,0] == float(row["metres"]) and y[k,j,4] == float(row["recovery"])
    print(len(played),"uninterrupted agreements")


def participants():
    _,actors = outcomes.actors(s.SOURCE, False)
    weights = {k:actors[k] for k in CONTROLS}
    for signal,book in product(s.SIGNALS,n.BOOKS):
        indices = [i for i,case in enumerate(n.ENTRIES) if case[:2] == (signal, book)]
        assert [n.ENTRIES[i][2] for i in indices] == list(refine.SEEDS)
        weights[f"{signal}-{book}"] = [w[indices] for w in students()]
    return weights


def evaluate_block(table, y, weights, field):
    details, summary, values, indices = [], [], {}, {}
    for tag,group in weights.items():
        j,means,sampling = s.assess(group,table)
        z = y[np.arange(len(table.keys)),j]
        assert j.shape == (len(refine.SEEDS),len(table.keys))
        np.testing.assert_array_equal(z[:,:,0].mean(1),means)
        indices[tag] = j.astype(np.uint8)
        values[tag] = z[:,:,0]
        shuffled = np.take_along_axis(y[:,:,0].mean(0)[None,:],j,axis=1).mean(1)
        blocks = []
        for i,seed in enumerate(refine.SEEDS):
            stats = dict(metres=means[i], stochastic=sampling[i], shuffled=shuffled[i],
                         matching=shuffled[i]-means[i], survival=z[i,:,1].mean(), recovery=z[i,:,4].mean(),
                         deadline=np.mean(j[i]==20), exposed=z[i,:,9].mean())
            details.append(dict(field=field, method=tag, seed=seed, **stats))
            blocks.append(stats)
        summary.append(dict(field=field, method=tag, n=len(table.keys),
                            **{a:np.mean([r[a] for r in blocks]) for a in blocks[0]}))
    return details,summary,values,indices


def contrasts(values, field, draws=24000):
    pairs = [(f"reached-{a}", f"reached-{b}" if b in n.BOOKS else b) for a,b in CONTRASTS]
    pairs += [(f"reached-{a}",f"exact-{a}") for a in n.BOOKS]
    gaps = [values[b]-values[a] for a,b in pairs]
    intervals = None
    if field == "primary":
        stats = outcomes.bootstrap(gaps[:3],draws=draws,seed=302222)
        intervals = np.quantile(stats,[1/120,119/120],axis=0)
    rows = []
    for i,((a,b),g) in enumerate(zip(pairs,gaps,strict=True)):
        lo,hi = intervals[:,i] if intervals is not None and i<3 else ("","")
        count = g.mean(1)
        rows.append(dict(field=field, method=a, control=b, metres=g.mean(), lower=lo, upper=hi,
                         positive=int((count>0).sum()), negative=int((count<0).sum()),
                         min_seed=count.min(), max_seed=count.max(), wins=int((g>0).sum()),
                         losses=int((g<0).sum()), equal=int((g==0).sum())))
    return rows


def generate(dest, repeat):
    a = s.HERE/"evidence/field"
    item = outcomes.field(a,"leg",False)
    blocks = {"primary":(item.table,item.outcomes,item.proof)}
    paths = [a/"leg.json", n.ROOT/"live/receipt.json"]
    if repeat:
        block = both.grid(both.ROOT/"field","leg")
        assert set(item.table.keys).isdisjoint(block[0].keys)
        blocks["repeat"] = block
        paths.append(both.ROOT/"field/leg.json")
    weights = participants()
    details, summary, differences = [], [], []
    for name,(table,y,proof) in blocks.items():
        d,r,values,j = evaluate_block(table,y,weights,name)
        if name == "primary":
            compare(n.ROOT/"live", table,y,proof,j)
        details.extend(d)
        summary.extend(r)
        differences.extend(contrasts(values,name))
        with (dest/f"{name}.npz").open("xb") as f:
            np.savez_compressed(f,**j)
    for name,rows in (("by_seed",details),("means",summary),("contrasts",differences)):
        refine.write(dest/f"{name}.csv",rows)
    both.manifest(dest, dict(inputs=inputs(), evidence=[c.sha(p) for p in paths],
                            files={p.name:c.sha(p) for p in sorted(dest.iterdir())}))


def check(repeat, write):
    folder = n.ROOT/("repeat" if repeat else "primary")
    if write:
        folder.mkdir(exist_ok=False)
        generate(folder, repeat)
    else:
        with TemporaryDirectory() as root:
            generate(Path(root), repeat)
            assert sorted(p.name for p in Path(root).iterdir()) == sorted(p.name for p in folder.iterdir())
            for p in Path(root).iterdir():
                assert p.read_bytes() == (folder/p.name).read_bytes(),p.name
    if repeat:
        for file in ("means","by_seed","contrasts"):
            rows = refine.read_rows(folder/f"{file}.csv")
            assert [r for r in rows if r["field"]=="primary"] == refine.read_rows(
                n.ROOT/f"primary/{file}.csv")
    print((folder/"contrasts.csv").read_text())


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--live",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--repeat",action="store_true")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.live:
        live(args.live, args.workers)
    else:
        check(args.repeat,args.write)
