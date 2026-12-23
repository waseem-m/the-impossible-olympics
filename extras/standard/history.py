"""Recount archived development attempts without reading the old championship bank."""

from collections import Counter, defaultdict
from statistics import median

from .files import (
    ACADEMY,
    CHAIN,
    CLINIC,
    EARLY,
    LATE,
    LEDGER,
    MEM,
    MID,
    OUT,
    PRIOR,
    SLOT,
    SOURCE,
    SPRING,
    TEACH,
    data,
    dump,
    local,
    mean_shape,
    read,
    sha,
    table,
    weight,
)


def stages():
    records = {r["trial"]: r for r in data(LEDGER)}
    total = 0
    parent = None
    for name, k in CHAIN:
        folder = SOURCE / name
        raw = read(folder / "config.json")
        cfg = raw["cfg"]
        ledger = records[name]
        p = folder / f"{k}.pt"
        assert raw["parent"] == parent
        assert cfg["seed"] == int(ledger["seed"]) and cfg["task"] == "walk"
        step = cfg.get("size", 2048)
        assert step * cfg["rounds"] == int(ledger["decisions"])
        assert int(ledger["ancestry_decisions"]) - int(ledger["decisions"]) == total
        w = weight(p)
        features, width, params = mean_shape(w)
        hist = data(folder / "progress.csv")
        assert int(hist[k - 1]["steps"]) == k * step
        assert sha(folder / "0.pt") == raw["initial"]
        yield dict(
            name=name,
            seed=cfg["seed"],
            parent=parent or "",
            origin=total,
            round=k,
            full_rounds=cfg["rounds"],
            decisions_per_round=step,
            inherited_run=k * step,
            cumulative=total + k * step,
            inputs=features,
            width=width,
            actor=params,
            optimizer_steps=k * step * raw["args"]["n_epochs"] // raw["args"]["batch_size"],
            screens_through=k // cfg["interval"] if "interval" in cfg else "",
            wall_seconds=round(float(hist[k - 1]["wall"]), 3),
            config=sha(folder / "config.json"),
            sha=sha(p),
        )
        parent = sha(p)
        total += k * step
    assert total == LATE


def replay():
    original = SOURCE / "cadence/long"
    assert all(
        sha(original / p) == sha(SPRING / p)
        for p in ["first.json", *(f"{k}.pt" for k in range(0, 1793, 128))]
    )
    for a, b in zip(data(original / "progress.csv"), data(SPRING / "progress.csv"), strict=True):
        del a["wall"], b["wall"]
        assert a == b
    assert int(a["round"]) == 1792
    return sha(SPRING / "960.pt")


def recount():
    b = CLINIC / "clinic/evidence/budget"
    paths = [
        b / "specialist.csv.gz",
        CLINIC / "clinic/evidence/visitors/fresh.csv",
        TEACH / "teacher/evidence/rematch-exam/attempts.csv.gz",
        MEM / "memory/evidence/pilots/overhead.json",
    ]
    counts = Counter()
    groups = defaultdict(set)
    for r in data(paths[0]):
        k = int(r["check"])
        assert int(r["decisions"]) == PRIOR + 4096 * k
        counts[k] += int(r["success"])
        assert r["key"] not in groups[k]
        groups[k].add(r["key"])
    assert set(groups) == set(range(0, 1793, 128)) | {960}
    assert len(groups[0]) == 144 and all(t == groups[0] for t in groups.values())
    for r in data(b / "spring.csv"):
        k = int(r["check"])
        assert int(r["all144"]) == counts[k] and r["sha"] == sha(SPRING / f"{k}.pt")
    mask = defaultdict(dict)
    for r in data(paths[1]):
        if r["visitor"] == "Spring" and r["denominator"] == "12":
            x = mask[r["masked"]]
            assert r["key"] not in x
            x[r["key"]] = int(r["success"])
    assert len(mask) == 4 and all(len(x) == 96 and x.keys() == mask["none"].keys() for x in mask.values())
    t = defaultdict(dict)
    for r in data(paths[2]):
        key = (r["rep"], int(r["key"]), r["skill"])
        d = t[r["method"]]
        assert key not in d
        d[key] = int(r["success"])
    methods = {}
    for m, d in t.items():
        seeds = range(86426, 86434) if "-" in m else ("",)
        assert set(d) == {
            (str(i), k, s) for i in seeds for k in range(437004, 437052) for s in ("race", "tour")
        }
        methods[m] = {s: sum(x for (_, _, task), x in d.items() if task == s) for s in ("race", "tour")}
    assert len(t) == 10 and t["early-copy"] == {
        (str(i), k, s): x for (_, k, s), x in t["early"].items() for i in range(86426, 86434)
    }

    def diff(s):
        return methods["late-ppd"][s] - methods["late-ppo"][s]

    lost = gained = 0
    for key, x in t["late-ppd"].items():
        y = t["late-ppo"][key]
        gained += int(x > y)
        lost += int(x < y)
    timings = read(paths[3])
    ms = {name: median(rows) for name, rows in timings["milliseconds"].items()}
    return dict(
        rows={local(p): sha(p) for p in paths},
        standard144=counts,
        masks96={k: sum(v.values()) for k, v in mask.items()},
        by_course=methods,
        ppd_minus_ppo={
            "net_standard": diff("race"),
            "net_shifted": diff("tour"),
            "standard_share_net": diff("race") / (diff("race") + diff("tour")),
            "paired_gained": gained,
            "paired_lost": lost,
        },
        update_milliseconds=ms,
        updates=timings["batches"],
        extra={k: ms[k] / ms["off"] - 1 for k in ("zero", "coach")},
    )


def main():
    source = list(stages())
    assert (
        source[-1]["origin"] == PRIOR
        and PRIOR + 1280 * 4096 == EARLY
        and PRIOR + 960 * 4096 == MID == 384 * SLOT
    )
    common = weight(ACADEMY / "academy-3301/384.pt")
    result = dict(
        archive=recount(),
        matched_sha=replay(),
        academy_mean=mean_shape(common),
        specialist_mean=mean_shape(weight(SPRING / "1280.pt")),
    )
    assert result["academy_mean"] == (64, 64, 8710) and result["specialist_mean"] == (413, 64, 31046)
    dest = OUT / "historical"
    table(dest / "ancestry.csv", source)
    dump(dest / "recount.json", result)
    print(result)


if __name__ == "__main__":
    main()
