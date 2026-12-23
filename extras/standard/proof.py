"""Small disjoint trials. Exercise the on-disk and physics pipeline before opening validation."""

from argparse import ArgumentParser
from . import priority
from .files import OUT, SOURCE, read, sha, weight, data


def race():
    from . import pipeline as p, courses as c
    from .judging import certified

    ns = p.namespace()
    actors = p.unique([p.catalog.inventory([k])[-1] for k in ("academy", "specialist")])
    receipt = p.batch("engineering", "development", actors, 2, ns)
    assert receipt == p.recorded("engineering", "development", actors, ns)
    assert receipt["rows"] == len(list(p.collect(ns, "development", actors))) == 72
    actor = list(actors.values())[-1]
    for panel in c.PANELS:
        k = c.BASE["development"]
        kwargs = dict(actor=actor, panel=panel, key=k, draw=0, check=p._REF[panel, k], force=True)
        first = certified(**kwargs)
        assert first["native"] and first == certified(**kwargs)
        assert certified(**dict(kwargs, draw=1))["actions"] != first["actions"]
    print("Engineering complete", ns, receipt["rows"])


def optimizer(label):
    from .restore import capture, ROOT, BULK
    from archive_store import bind

    assert label.isalnum()
    bind(BULK, expected=5 << 20)
    lab = "bound/six"
    cfg = dict(read(SOURCE / lab / "config.json")["cfg"], rounds=2, interval=1, seed=883522)
    folder = ROOT / ("engineering-" + label)
    stages = []
    for k in (1, 2):
        here = folder / str(k)
        trace = capture(here, lab, cfg, k, True)
        stage = here / lab
        assert trace["steps"] == 2048 * k
        assert weight(stage / "adam.pt")["optimizer_steps"] == trace["optimizer_steps"] == 56 * k
        assert len(data(stage / "progress.csv")) == k
        stages.append(stage)
    for path in ("0.pt", "1.pt", "first.json"):
        assert sha(stages[0] / path) == sha(stages[1] / path)
    print("Truncation at one of two updates reproduced", label, 6144, "engineering decisions")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("kind", choices=("race", "optimizer"))
    p.add_argument("--label", default="first")
    a = p.parse_args()
    priority.guard()
    race() if a.kind == "race" else optimizer(a.label)
