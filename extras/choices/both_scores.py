"""Acquisition, retention and consolidation with one choice of runner at a time."""
from argparse import ArgumentParser
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from choices import both as b, core as c, outcomes as out, refine, second
from rival import evaluate, track

BENCH = ("parent", *second.ALPHA, "routed", "clock-pair", "foresight")
ACTORS = tuple(product(second.SIGNALS, BENCH))
MARGINS = {"acquisition": 6., "retention": -2., "consolidation": 1.}
SEED = 387222


def expected_code(root):
    return json.loads(json.dumps(b.identity(root/"fits", True)))


def receipt(root, component):
    doc = out.load(root/component/"receipt.json")
    for key, entry in expected_code(root).items():
        assert doc[key]==entry, key
    return doc


def foresight(table):
    """The deadline stands for a runner that fell before its next observation."""
    legal = np.column_stack((table.active, np.ones(len(table.keys), dtype=bool)))
    idx = np.where(legal, table.costs, np.inf).argmin(axis=1)
    np.testing.assert_array_equal(table.costs[np.arange(len(idx)),idx], table.costs.min(axis=1))
    return idx


def round_robin(weights, table, runner, fixed):
    """Return both deterministic indices and the integrated stochastic distance per fit."""
    rows = {}
    for pair, group in weights.items():
        rows[pair] = second.assess(group, table)
    shape = rows[b.PARENT][0].shape

    def fixed_rule(picks):
        indices = np.broadcast_to(np.asarray(picks, dtype=int), shape)
        d = table.costs[np.arange(shape[1]), indices].mean(axis=1)
        return indices, d, d

    pool = {}
    for rule in ACTORS:
        signal, method = rule
        if method == "parent" or (method=="routed" and runner=="leg"):
            pool[rule] = rows[b.PARENT]
        elif method=="routed":
            pool[rule] = rows[signal, "new"]
        elif method=="clock-pair":
            pool[rule] = fixed_rule(fixed[runner])
        elif method=="foresight":
            pool[rule] = fixed_rule(foresight(table))
        else:
            pool[rule] = rows[rule]
    return pool


def score_runner(weights, runner, item, fixed, seeds=refine.SEEDS):
    table, y, proof = item
    n = len(table.keys)
    assert y.shape==(n, 21, 11) and proof.shape==(n, 21)
    assert np.all(np.char.str_len(proof)==64)
    assert np.array_equal(y[:, :, 4], y[:, :, 6]-y[:, :, 5])
    assert np.all((y[:, :, 1]==0)|(y[:, :, 1]==1))
    assert np.all(y[:, :, 2][y[:, :, 1]==1]==track.END)
    assert np.array_equal(y[:, :, 9], y[:, :, 3]>0)
    end = track.TIMES + track.DELAY + track.DURATION
    assert np.array_equal(y[:, :, 10], (y[:, :, 2]>end)|((y[:, :, 2]==end)&(y[:, :, 1]==1)))
    values, details, indices = {}, [], {}
    for (sig, who), (picks, means, sampling) in round_robin(weights, table, runner, fixed).items():
        assert picks.shape == (len(seeds), n)
        z = y[np.arange(n), picks]
        np.testing.assert_array_equal(z[:, :, 0].mean(1), means)
        values[sig, who] = z[:, :, 0]
        indices[f"{runner}/{sig}/{who}"] = picks.astype(np.uint8)
        for j, seed in enumerate(seeds):
            details.append(dict(runner=runner, signal=sig, method=who, seed=seed, metres=means[j],
                                stochastic=sampling[j], survival=z[j,:,1].mean(),
                                recovery=z[j,:,4].mean(), deadline=np.mean(picks[j]==20),
                                announced=z[j,:,8].mean(), exposed=z[j,:,9].mean(),
                                restored=z[j,:,10].mean(), weak_s=z[j,:,3].mean()/track.HZ))
    return values, details, indices


def matrices(values):
    """Pair by start first. Carry the same parent and the same reset through both opponents."""
    relay, switch = (values[name] for name in b.RUNNERS)
    equal = {k: (relay[k]+switch[k])/2 for k in ACTORS}
    result = {}
    for signal in second.SIGNALS:
        parent, student = (signal, "parent"), (signal, "memory3")
        result[signal, "acquisition"] = switch[parent]-switch[student]
        result[signal, "retention"] = relay[parent]-relay[student]
        result[signal, "consolidation"] = equal[signal, "new"]-equal[student]
        result[signal, "vs-mixed"] = equal[signal, "mixed"]-equal[student]
        result[signal, "vs-routed"] = equal[signal, "routed"]-equal[student]
    result["reached-minus-exact", "memory-effect"] = (
        result["reached", "consolidation"]-result["exact", "consolidation"])
    return equal, result


def contrasts(values, draws=24000):
    equal, diffs = matrices(values)
    rows = []
    for label, keep in (("all", slice(None)), ("outside-pilot", slice(4, None))):
        gaps = [v[keep] for v in diffs.values()]
        scores = out.bootstrap(gaps, draws=draws, seed=SEED)
        for i, (signal, name) in enumerate(diffs):
            primary = label=="all" and signal=="reached" and name in MARGINS
            lower, upper = np.quantile(scores[:,i], [.025, .975])
            bound = np.quantile(scores[:,i], .05/3) if primary else None
            gain = gaps[i].mean(axis=1)
            rows.append(dict(group=label, signal=signal, comparison=name,
                             mean_m=gaps[i].mean(), low95=lower, high95=upper,
                             parents=len(gain), positive=int((gain>0.).sum()),
                             smallest=gain.min(), largest=gain.max(),
                             primary=int(primary), lower=bound, margin=MARGINS[name] if primary else None,
                             passed=int(bound>MARGINS[name]) if primary else None))
    return equal, rows


def aggregate(details, equal):
    output = []
    for sig, who in ACTORS:
        row = dict(signal=sig, method=who)
        for runner in b.RUNNERS:
            samples = [v for v in details if (v["signal"], v["method"], v["runner"])==(sig, who, runner)]
            assert len(samples)==len(refine.SEEDS)
            for key in ("metres", "stochastic", "survival", "recovery", "deadline", "announced",
                        "exposed", "restored", "weak_s"):
                row[runner+"_"+key] = np.mean([v[key] for v in samples])
        row["equal"] = equal[sig, who].mean()
        np.testing.assert_allclose(row["equal"], (row["leg_metres"]+row["all_metres"])/2,
                                   atol=1.e-12, rtol=0.)
        output.append(row)
    return output


def verify_live(root, trials, indices):
    proof = receipt(root, "live")
    assert proof["sha"] == c.sha(root/"live/played.csv")
    rows = refine.read_rows(root/"live/played.csv")
    assert len(rows)==proof["rows"]==1344
    for row, (runner, k, (s,t), seed) in zip(rows, b.menu(), strict=True):
        assert (row["runner"], int(row["key"]), row["signal"], row["method"], int(row["seed"]))==(
            runner, k, s, t, seed)
        field = "reached" if (s,t)==b.PARENT else s
        pos = b.KEYS.index(k)
        picked = int(indices[f"{runner}/{field}/{t}"][refine.SEEDS.index(seed),pos])
        assert int(row["index"])==picked
        _, outcomes, hashes = trials[runner]
        assert hashes[pos,picked]==row["trace"]
        assert outcomes[pos,picked,0]==float(row["metres"])
        assert outcomes[pos,picked,4]==float(row["recovery"])
    print(len(rows), "uninterrupted agreements")


def verify(root, write=False):
    proof = receipt(root, "field")
    weights = b.load(root/"fits")
    _, _, _, fixed = second.data()
    values, details, indices, trials = {}, [], {}, {}
    for runner in b.RUNNERS:
        file = f"{runner}.json"
        assert c.sha(root/"field"/file)==proof["files"][file]
        assert out.load(root/"field"/file)["protocol"]==c.sha(b.repeated.PROTOCOL)
        trial = trials[runner] = b.grid(root/"field",runner)
        values[runner], rows, idx = score_runner(weights,runner,trial,fixed)
        details.extend(rows)
        indices.update(idx)
    verify_live(root,trials,indices)
    equal, comparisons = contrasts(values)
    summary = aggregate(details,equal)
    fields = {"seeds":details, "summary":summary, "contrasts":comparisons}
    target = root/"scores"
    if write:
        target.mkdir(parents=True,exist_ok=False)
        for name, rows in fields.items():
            evaluate.export(target/(name+".csv"),rows)
        with (target/"announcements.npz").open("xb") as f:
            np.savez_compressed(f,**indices)
    with TemporaryDirectory() as tmp:
        for name, rows in fields.items():
            file = Path(tmp)/(name+".csv")
            evaluate.export(file,rows)
            assert file.read_bytes()==(target/file.name).read_bytes()
    with np.load(target/"announcements.npz",allow_pickle=False) as a:
        assert set(a.files)==set(indices)
        for k,y in indices.items():
            np.testing.assert_array_equal(a[k],y)
    tests = [row for row in comparisons if row["primary"]]
    assert len(tests)==3
    for row in tests:
        print(row["comparison"],row["mean_m"],row["lower"],row["passed"])
    print("Joint criterion",all(row["passed"] for row in tests))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--root",type=Path,default=b.ROOT)
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    verify(a.root,a.write)
