"""Recreate all scores, frequencies and transfer results from the portable arrays."""
from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from rival import archive as ar,evaluate as ev,game as g,track as t

SCORES = ("benefit","summary","frequencies","timing","seeds","online")
DEST = ar.EVIDENCE/"challenge"


def pack(folder,dest):
    path = t.OUT/folder
    assert all(t.sha(path/k)==t.sha(ar.EVIDENCE/k) for k in ar.FILES)
    dest.mkdir(parents=True,exist_ok=False)
    for file in SCORES:
        copyfile(path/(file+".csv"),dest/(file+".csv"))
    for name in t.RUNNERS:
        npz = name+"-challenge.npz"
        copyfile(t.OUT/npz,dest/npz)
        proof = ar.read(t.OUT/"traces"/(name+"-challenge")/"source.json")
        assert proof["source"]==t.sha(t.BASE/"track.py") and proof["collector"]==t.sha(t.BASE/"collect.py")
        assert proof["protocol"]==t.sha(t.BASE/"PROTOCOL.md") and proof["body"]==t.sha(t.WALK_XML)
        assert proof["runner"]==t.entrant(name)["sha256"] and proof["starts"]==list(t.SPLIT["challenge"])
        assert proof["physics"]==t.sha(t.BASE.parent/"running.py")
        bank = ar.table(dest,name,"challenge")
        with np.load(path/"matched.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z[name+"_keys"],bank.keys)
            np.testing.assert_array_equal(z[name+"_outcomes"],bank.outcomes)
    receipt = dict(fixed=t.sha(ar.ARCHIVE/"receipt.json"),sources=ar.sources(),
                   on_track=t.sha(t.BASE/"live_test.py"),files=ar.index(dest))
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def independent(values,actions,fixed,draws,seed=76299):
    """Evaluate the same bootstrap draws by summing seed-specific contrasts separately."""
    m,n = actions.shape
    y = values[np.arange(n),actions]
    assert values.shape==(n,t.COUNT)
    gen = np.random.default_rng(seed)
    blocks = []
    for first in range(0,draws,300):
        d = min(300,draws-first)
        start = gen.multinomial(n,np.full(n,1/n),size=d)/n
        fit = gen.multinomial(m,np.full(m,1/m),size=d)/m
        averages = start@values
        control = np.zeros((d,2))
        for col,plan in enumerate(actions):
            predicted = start@y[col]
            # At each position a permutation draws uniformly from the full resampled list.
            baseline = (averages[:,plan]*start).sum(axis=1)
            control[:,0] += fit[:,col]*(averages[:,fixed]-predicted)
            control[:,1] += fit[:,col]*(baseline-predicted)
        blocks.append(control)
    return np.concatenate(blocks)


def measurements(score,outcomes):
    data = outcomes.reshape(-1,len(ev.METRICS))
    np.testing.assert_allclose(np.array([float(score[k]) for k in ev.METRICS]),
                               data.mean(axis=0)/ev.DIVISOR,rtol=2e-11,atol=1e-11)
    assert abs(float(score["recovery"])-(float(score["at_b2"])-float(score["at_b"])))<1e-9


def frequencies(bank,source):
    rows = np.asarray(source)
    n = len(bank.keys)
    indices = np.arange(n)
    # (assessor, key, statistic) including a constant action on every key.
    return bank.outcomes[indices,rows.reshape(-1,n)]


def verify_runner(dest,name,locked,models,online,deep):
    runner = t.entrant(name)["name"]
    bank = ar.table(dest,name,"challenge")
    n = len(bank.keys)
    def data(sheet):
        return [v for v in ar.rows(dest/(sheet+".csv")) if v["runner"]==runner]
    def share(method,mass):
        actual = [v for v in data("frequencies") if v["method"]==method]
        np.testing.assert_array_equal([float(v["announce"]) for v in actual],t.TIMES/t.HZ)
        np.testing.assert_allclose([float(v["share"]) for v in actual],mass,atol=1e-14)
    summaries = {v["method"]:v for v in data("summary")}
    assert len(summaries)==10
    means = bank.outcomes.mean(axis=0)
    for j,row in enumerate(data("timing")):
        assert t.TIMES[j]/t.HZ==float(row["announce"])
        measurements(row,bank.outcomes[:,j])
    fixed = locked["best"][name]
    left = ((bank.sensors[:,:,6]==1)&(bank.sensors[:,:,5]==0)&bank.active)
    # The independent implementation uses a sentinel in the final column.
    left[:,-1] = True
    for method,plan in (
        ("usual",np.full(n,t.REGULAR)),("fixed",np.full(n,fixed)),
        ("test-clock",np.full(n,np.argmin(means[:,0]))),("left",left.argmax(1)),
        ("hindsight",bank.outcomes[:,:,0].argmin(1))):
        measurements(summaries[method],frequencies(bank,plan))
        share(method,np.bincount(plan,minlength=t.COUNT)/n)
    measurements(summaries["uniform"],bank.outcomes)
    share("uniform",np.full(t.COUNT,1/t.COUNT))
    selections = {}
    for mode in g.MODES:
        actions = []
        for seed in g.SEEDS:
            rule = g.StopRule(models[g.label(mode,locked["mode"][mode],seed)])
            plan = g.assign(bank,mode,rule)
            actions.append(plan)
            row, = [v for v in data("seeds") if v["method"]==mode and int(v["seed"])==seed]
            measurements(row,frequencies(bank,plan))
            assert int(row["unique_times"])==len(set(plan))
            assert np.isclose(float(row["reassigned"]),means[plan,0].mean(),atol=1e-11,rtol=0.)
            for i,key in enumerate(bank.keys[:8]):
                tested = online.pop((name,mode,seed,int(key)))
                j = plan[i]
                assert float(tested["announce"])==t.TIMES[j]/t.HZ
                assert tested["trace"]==bank.proof[i,j]
                assert float(tested["metres"])==bank.outcomes[i,j,0]
                assert float(tested["recovery"])==bank.outcomes[i,j,4]
        plans = np.stack(actions)
        selections[mode] = plans
        measurements(summaries[mode],frequencies(bank,plans))
        measurements(summaries[mode+"-reassigned"],means[plans])
        mass = np.bincount(plans.ravel(),minlength=t.COUNT)/plans.size
        share(mode,mass)
        share(mode+"-reassigned",mass)
    dist = bank.outcomes[:,:,0]
    draws = ev.cross_boot(dist,selections["state"],fixed)
    if deep:
        alt = independent(dist,selections["state"],fixed,ev.DRAWS)
        np.testing.assert_allclose(draws,alt,atol=5e-12,rtol=0.)
    for col,ref in enumerate(("fixed","state-reassigned")):
        pair, = [v for v in data("benefit") if v["control"]==ref]
        ends = np.quantile(draws[:,col],[.0125,.9875])
        np.testing.assert_allclose(ends,[float(pair[k]) for k in ("lower","upper")],atol=1e-12,rtol=0.)
        gap = float(summaries[ref]["metres"])-float(summaries["state"]["metres"])
        assert abs(gap-float(pair["benefit"]))<1e-12
    print(runner,"verified",n*t.COUNT,"starts × times and",len(g.SEEDS)*2*n,"learned assignments")


def verify(dest=DEST,deep=False):
    doc = ar.read(dest/"receipt.json")
    assert ar.index(dest)==doc["files"] and doc["sources"]==ar.sources()
    assert doc["fixed"]==t.sha(ar.ARCHIVE/"receipt.json") and doc["on_track"]==t.sha(t.BASE/"live_test.py")
    _,locked = ar.inspect()
    policies = ar.states()
    on = ar.rows(dest/"online.csv")
    online = {(z["name"],z["mode"],int(z["seed"]),int(z["key"])):z for z in on}
    assert len(online)==len(on)==384
    expected = (4,20,2*10*t.COUNT,2*t.COUNT,4*len(g.SEEDS))
    for name,size in zip(SCORES[:-1],expected,strict=True):
        assert len(ar.rows(dest/(name+".csv")))==size
    for name in t.RUNNERS:
        verify_runner(dest,name,locked,policies,online,deep)
    assert not online
    print("All 384 uninterrupted decisions, distances, recoveries and pose digests matched")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--dest",type=Path,default=DEST)
    a.add_argument("--pack",metavar="GRID")
    a.add_argument("--independent",action="store_true")
    args = a.parse_args()
    if args.pack:
        pack(args.pack,args.dest)
    verify(args.dest,args.independent)
