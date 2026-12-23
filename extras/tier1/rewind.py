"""SD4 feasibility. Use the verified fork engine in a separate module namespace."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from academy.environment import layout
from teacher import chance, chance_screen, last_bar
from tier1.common import HERE, root, rows, save, sha, read, write_csv


def isolated():
    spec = spec_from_file_location("tier1._earlier", chance.__file__)
    m = module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    m.GAPS = (3.4, 2.6)
    m.OPTIONS = ((0., -1, 0.), *product(m.GAPS, range(6), (-.45, .45)))
    assert m.WIDTH == 15 and len(m.OPTIONS) == 25
    assert chance.GAPS == (1.8, 1.1)
    return m


def summarize(records):
    matrix = {}
    for r in records:
        i = (r["skill"], int(r["key"]))
        w = matrix.setdefault(i, {})
        assert int(r["choice"]) not in w
        w[int(r["choice"])] = int(r["success"])
    assert len(matrix) == 24 and all(set(v) == set(range(25)) for v in matrix.values())
    scores = {}
    for skill in ("race", "tour", "high", "both"):
        t = np.array([[v[k] for k in range(25)] for (s, i), v in matrix.items()
                      if s == skill or skill == "both" or (skill == "high" and layout(s, i)[-1][1] >= .32)])
        best = int(t.sum(0).argmax())
        scores[skill] = dict(attempts=len(t), unchanged=int(t[:, 0].sum()),
                             best=int(t[:, best].sum()), choice=best, oracle=int(t.max(1).sum()),
                             rescued=int((t.max(1)-t[:, 0]).sum()), by_choice=t.sum(0).tolist())
    return scores


def previous():
    prev = chance_screen.DEST
    proof = read(prev/"receipt.json")
    for k, v in proof["files"].items():
        assert sha(prev/k) == v
    assert sha(chance.__file__) == proof["sources"]["chance.py"]
    old = summarize(rows(prev/"trials.csv"))
    assert [old["both"][k] for k in ("unchanged", "best", "oracle")] == [8, 10, 10]
    last_bar.archive()
    return old


def run():
    start = monotonic()
    old = previous()
    m = isolated()
    d = root()/"sd4"
    d.mkdir(parents=True, exist_ok=True)
    audits = steps = 0
    records = []
    for skill in ("race", "tour"):
        for key in last_bar.TRAIN:
            p = d/f"{skill}-{key}.json"
            if not p.exists():
                trials, state, n, a = m.branches(skill, key, key == last_bar.TRAIN.start, True)
                assert len(trials) == 25
                save(p, dict(trials=trials, steps=n, audits=a, observation=state.tolist()))
            data = read(p)
            audits += data["audits"]
            steps += data["steps"]
            records.extend(data["trials"])
    new = summarize(records)
    t = new["both"]
    passed = t["rescued"] >= 6 and t["oracle"]-t["best"] > 3
    assert all(old[k]["unchanged"] == new[k]["unchanged"] for k in new)
    write_csv(d/"trials.csv", records)
    result = dict(old=old, earlier=new, passed=passed, trials=len(records), commands=steps,
                  uninterrupted=audits, seconds=monotonic()-start, choices=m.OPTIONS,
                  protocol=sha(HERE/"HURDLES.md"), source=sha(Path(__file__)),
                  original=sha(chance_screen.DEST/"receipt.json"), sha=sha(d/"trials.csv"))
    save(d/"done.json", result)
    print(t, passed)


if __name__ == "__main__":
    run()
