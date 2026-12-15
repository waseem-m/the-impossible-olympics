"""Repeat the selected whole-body training schedule without selection or reseeding."""
import argparse

from batch import read, write_json, records
from protocol import ROOT, digest
from results import spread, table
from walk import BASE, config, execute
from walker_trials import test_group

SEEDS = list(range(63801, 63809))
KEYS = list(range(95601, 95701))
ARMS = {"parent": (1024, .0001), "reduced": (480, .00003), "constant": (480, .0001)}
HOME = BASE / "replication"


def name(seed, arm):
    return f"replication/{seed}/{arm}"


def jobs(parents):
    for seed in SEEDS:
        parent = name(seed, "parent")
        for arm, (n, rate) in ARMS.items():
            if (arm == "parent") != parents:
                continue
            if parents:
                cfg = config(seed, True, rate, rounds=n)
            else:
                source = (BASE / parent / "1024.pt").relative_to(ROOT)
                assert (ROOT / source).is_file()
                cfg = config(seed + 100, True, rate, rounds=n, init=str(source),
                             parent=parent, prior=1024, interval=32, audit_fork=True)
            yield name(seed, arm), cfg


def check_forks():
    hashes = []
    for seed in SEEDS:
        original, reduced, constant = [BASE / name(seed, arm) for arm in ARMS]
        checksum = read(original / "done.json")["final"]
        hashes.append(checksum)
        configs = [read(x / "config.json") for x in (reduced, constant)]
        for arm, cfg in zip(("reduced", "constant"), configs):
            assert cfg["init"] == checksum
            assert cfg["args"].pop("learning_rate") == cfg["cfg"].pop("lr") == ARMS[arm][1]
            assert cfg["args"]["seed"] == cfg["cfg"]["seed"] == seed + 100
        for k in ("args", "cfg", "net", "xml"):
            assert configs[0][k] == configs[1][k]
        a, b = [read(x / "rollout.json") for x in (reduced, constant)]
        assert a == b and len(a) == 8
        r, c = [records(x / "monitor.csv")[0] for x in (reduced, constant)]
        for k in ("reward", "resets", "saturation", "ev"):
            assert r[k] == c[k]
    assert len(set(hashes)) == len(SEEDS)


def summarize(stats):
    paired = []
    for seed in SEEDS:
        row = dict(seed=seed)
        for arm in ARMS:
            (s,) = [r for r in stats if r["name"] == name(seed, arm)]
            assert int(s["round"]) == ARMS[arm][0] and int(s["n"]) == 100
            for metric in ("finish", "goal"):
                row[arm + "_" + metric] = round(100 * float(s[metric]))
            row[arm + "_m"] = float(s["metres"])
        for k in ("goal", "finish", "m"):
            row["difference_" + k] = row["reduced_" + k] - row["constant_" + k]
        paired.append(row)
    table("walker_forks", paired)
    out = []
    for k in list(paired[0])[1:]:
        values = [r[k] for r in paired]
        passed = "" if k.startswith("difference") or k.endswith("_m") else sum(v >= 95 for v in values)
        out.append(dict(metric=k, passed=passed, **spread(values)))
    table("walker_forks_summary", out)
    for x in out:
        print(x["metric"], round(x["mean"], 3), x["positive"], "positive, at 95", x["passed"])


def main(n, analyze):
    assert (BASE / "test/results.csv").is_file()
    HOME.mkdir(exist_ok=True)
    write_json(HOME / "protocol.json", dict(seeds=SEEDS, keys=KEYS, arms=ARMS,
               plan=digest(ROOT / "design/WALKER_REPLICATION.md")))
    if not analyze:
        for parents in (True, False):
            execute(list(jobs(parents)), n)
    check_forks()
    if analyze:
        stats = records(HOME / "review/summary.csv")
    else:
        items = [(name(s, arm), ARMS[arm][0]) for s in SEEDS for arm in ARMS]
        stats = test_group(items, KEYS, HOME / "review", n)
    summarize(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    main(args.j, args.summarize)

