"""Read the published Academy evidence for tables, figures and the text report."""

from collections import defaultdict
import csv
import json
from statistics import mean

import numpy as np

from academy.analysis import Review, FAMILY
from academy.examine import CURVE, PASSKEYS, SEEDS
from academy.environment import EXAMS, HOME
from academy.timetable import ARMS


def numeric(t):
    if t is None or t == "":
        return None
    try:
        return int(t)
    except ValueError:
        try:
            return float(t)
        except ValueError:
            return t


def table(filename):
    with (HOME / "evidence" / (filename + ".csv")).open() as f:
        return [{k: numeric(v) for k, v in r.items()} for r in csv.DictReader(f)]


def index(rows, *keys):
    def slot(r):
        return tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]

    d = {slot(r): r for r in rows}
    assert len(d) == len(rows)
    return d


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return dict(g)


def total(rows, k):
    return sum(r[k] for r in rows)


class Data:
    def __init__(self):
        self.r = Review(HOME / "evidence/confirm.npz")
        assert self.r.seeds == list(SEEDS)
        self.n = len(SEEDS) * len(PASSKEYS)
        self.skills = EXAMS[:-1]
        self.sample_size = len(self.r.data)
        self.final = index(table("summary/final"), "arm")
        assert tuple(self.final) == ARMS
        self.results = index(table("summary/primary"), "arm")
        assert tuple(self.results) == FAMILY
        self.secondary = index(table("summary/secondary"), "question", "arm", "reference")
        self.changes = {a: self.r.scores(a) - self.r.scores("direct") for a in FAMILY}
        self.clear = [
            a
            for a, v in self.results.items()
            if v["lower"] > 0 and v["cross_lower"] > 0 and v["holm"] <= 0.05
        ]
        self.mutual = group(table("summary/head_to_head"), "arm", "opponent")
        self.curves = group(table("summary/curves"), "arm", "skill")
        self.earlier = group(table("summary/retention"), "arm", "skill")
        self.refresh = group(table("summary/refreshers"), "skill")
        self.transfers = index(table("transfer/contrasts"), "task", "measure", "arm", "ref", "slot")
        self.light = index(table("signals/effects"), "arm", "unit", "metric")
        self.alternate = group(table("rate-test/paired"), "arm", "metric")
        self.main = table("confirm-ledger")
        self.seconds = table("sensitivity-ledger")
        self.extra = table("transfer/actors")
        self.geometry = table("umpire/graduation")
        self.timings = json.loads((HOME / "evidence/workload.json").read_text())
        self.final_safety = self.r.data[
            (self.r.data["unit"] == 128) & (self.r.data["skill"] == EXAMS.index("race"))
        ]
        assert len(self.final_safety) == self.n * len(ARMS)
        self.samples = total(self.geometry, "poses")
        assert total(self.geometry, "passes") == sum(r["legal"] for r in self.final.values())
        assert (
            len(self.extra) == len(self.main) == len(self.geometry) == 112 and len(self.seconds) == 28
        )
        for a in ARMS:
            race = self.r.tests(a)
            assert race.shape == (16, 96)
            assert int(race.sum()) == self.final[a]["legal"]
            assert np.isclose(race.mean(), self.final[a]["estimate"])
            assert np.isclose(self.breadth(a), self.final[a]["breadth"])
            assert np.isclose(self.final[a]["area"], np.trapezoid(self.path(a), dx=1 / 16))
            assert len(self.alternate[a, "legal"]) == 4
            if a in FAMILY:
                assert np.isclose(self.changes[a].mean(), self.results[a]["estimate"])

    def rate(self, arm, skill="race", unit=128):
        return float(self.r.scores(arm, unit, skill).mean())

    def breadth(self, arm):
        return mean(self.rate(arm, t) for t in self.skills)

    def path(self, arm, task="race"):
        return np.array([self.r.tests(arm, u, task, short=True).mean() for u in CURVE])

    def clean(self, arm):
        ok = self.r.tests(arm).astype(bool)
        times = self.r.tests(arm, field="stop")[ok] * 0.002
        return float(times.mean()) if times.size else None

    def pairs(self, arm, ref="direct"):
        data = self.mutual[arm, ref]
        aggregate = {
            key: total(data, key) for key in ("win", "loss", "tie", "both_out", "both_valid")
        }
        assert sum(aggregate[k] for k in ("win", "loss", "tie", "both_out")) == self.n
        common = aggregate["both_valid"]
        delta = (
            sum(r["both_valid"] * (r["time_delta_s"] or 0) for r in data) / common if common else None
        )
        return {**aggregate, "time": delta}

    def loss(self, arm, t, regular=False):
        rows = (self.curves if regular else self.earlier)[arm, t]
        assert len(rows) == len(SEEDS)
        acquired = sum((r["mastery"] is not None) if regular else r["acquired"] for r in rows)
        severe = total(rows, "severe")
        assert 0 <= severe <= acquired
        then = None if regular else mean(r["then"] for r in rows)
        return acquired, severe, then

    def command(self, arm, u, field):
        return self.light[arm, u, field]["average"]

    def probe(self, cmd, coach, v, measure="success", ref="fresh"):
        return self.transfers[cmd, measure, coach, ref, v]

    def exposure(self):
        interruptions = total(self.timings.get("interrupted", []), "decisions")
        return (
            162529280,
            total(self.main, "decisions"),
            total(self.seconds, "decisions"),
            total(self.extra, "after"),
            interruptions,
        )


if __name__ == "__main__":
    d = Data()
    print("Exam records", d.sample_size, "native poses", d.samples)
    print("Supported improvements", d.clear, "training decisions", d.exposure())
    for name in ARMS:
        print(
            name,
            d.final[name]["legal"],
            "prefix",
            round(d.final[name]["prefix"], 3),
            "area",
            round(d.final[name]["area"], 4),
            "breadth",
            round(d.breadth(name), 4),
        )
        if name != "direct":
            print("versus direct", d.pairs(name))
    for a in ("academy", "revisit"):
        for t in d.skills:
            print(a, t, d.loss(a, t), d.rate(a, t), d.loss(a, t, True))
