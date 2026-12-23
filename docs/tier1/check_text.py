"""Reconcile the two reports and the presentation with published tables, offline.

First use the table and segment replay commands to verify those tables. This
second check guards against rounding, transposition, and denominator errors
when transferring selected statistics to the teaching materials.
"""
import csv
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "rl-study"
EXTRAS = HERE.parents[1] / "extras"
DATA = EXTRAS / "tier1/evidence"
RAW = json.loads((DATA / "tables/results.json").read_text())
PAPER = (HERE / "paper.txt").read_text()
SHOW = (HERE / "OPEN.html").read_text()
STUDY = (HERE / "STUDY.html").read_text().split("<!-- INTERACTIVE")[0]
SCHOOLS = {"T1": "E", "T5": "S", "T6": "X"}
PANELS = ("ordinary", "height", "spacing", "both")


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def row(chapter, label, values):
    doc = (BOOK / (chapter + ".md")).read_text() if chapter else PAPER
    cells = [label, *map(str, values)]
    assert any(cells == [c.strip() for c in line.strip("|").split("|")]
               for line in doc.splitlines()), (chapter, cells)


def score(test, arm, panel, block="all"):
    return RAW[test]["levels"][arm][panel][str(block)]


def running():
    ordered = ("Earth", "Moon", "Ice", "Weak leg", "Moon surprise", "Ice surprise",
               "Motor surprise", "Moon then ice", "Ice then Moon", "Five changing",
               "Three altered fixed", "All nine")
    code = ("earth", "moon", "ice", "leg", "to_moon", "to_ice", "to_leg", "moon_ice",
            "ice_moon", "dynamic", "altered", "nine")
    for label, panel in zip(ordered, code, strict=True):
        row("running-test", label, [
            f'{score(body+"-running", arm, panel)["metres"]:.2f}'
            for body in ("cat", "biped") for arm in SCHOOLS])
    for body in ("Cat", "Biped"):
        group = body.lower() + "-running"
        for block in RAW[group]["seeds"]:
            x = [score(group, a, "dynamic", block)["metres"] for a in SCHOOLS]
            delta = f"{x[2]-x[1]:+.2f}".replace("-", "−")
            row("running-test", f"{body} {block}", [*(f"{v:.2f}" for v in x), delta])
        for arm, sign in SCHOOLS.items():
            q = score(group, arm, "dynamic")
            assert q["n"] == 3 * 96 * 5
            counts = [f'{round(q[k]*q["n"]):,}' for k in ("reached", "restored", "survive")]
            means = [f'{q[k]:.3f}' if 0 < q[k] < .005 else f'{q[k]:.2f}'
                     for k in ("response", "recovery", "credited")]
            row("running-test", body + " " + sign, counts + means)
            if body == "Cat":
                for panel in ("dynamic", "leg"):
                    assert f'{score(group, arm, panel)["metres"]:.2f}' in SHOW
    assert RAW["biped-running"]["eligible"] == []
    gate = rows(DATA / "tables/parents.csv")
    assert max(int(x["reach11"]) for x in gate if x["group"] == "biped-running") == 10
    selectors = RAW["cat-running"]["rival"]
    for key, label in zip(("random", "fixed", "clock", "reassigned", "learned"),
                          ("Uniform random", "Best fixed time fitted on practice", "Clock-only PPO",
                           "Reassigned learned choices", "State-aware PPO"), strict=True):
        row(None, label, [f"{fmean(selectors[key]):.2f}"])


def hurdles():
    by_choice = {}
    for body, name in (("Biped", "Spring"), ("Cat", "Vault")):
        group = body.lower() + "-living"
        parent = [score(group, "parent", x) for x in PANELS]
        row(None, name, [f'{x["finishes"]}/{x["n"]}' for x in parent])
        keys = ("random", "ascending", "fixed", "hand", "reassigned", "learned")
        rival = RAW[group]["rival"]
        assert not rival["passes"]
        by_choice[name] = [f"{100*fmean(rival[k]):.2f}" for k in keys]
        row("hurdle-test", name, by_choice[name])
        familiar = []
        for action, label in (("ordinary", "ordinary"), ("randomized", "random"),
                              ("adversarial", "rival")):
            tests = [score(group, action, p) for p in (*PANELS, "attacked")]
            row("hurdle-test", body + " " + label, [t["finishes"] for t in tests])
            familiar.append(f'{tests[0]["finishes"]}/{tests[0]["n"]}')
        row(None, name + " family", familiar)
        if body == "Biped":
            assert all(v in SHOW for v in familiar)
    for i, name in enumerate(("Random", "Ascending", "Optimized fixed", "Handcrafted",
                              "Reassigned", "State-aware PPO")):
        row(None, name, [series[i]+"%" for series in by_choice.values()])
    for t in rows(DATA / "tables/transfers.csv"):
        if t["arm"] != "parent":
            continue
        p, lost, gained, neither = [int(t[x]) for x in ("preserved", "lost", "gained", "neither")]
        assert p+lost+gained+neither == 96
        assert p+lost == score(t["group"], "parent", "ordinary")["finishes"]
        assert p+gained == score(t["group"], "parent", t["shift"])["finishes"]
        if (t["group"], t["shift"]) == ("cat-living", "height"):
            assert (p,lost,gained,neither) == (39,23,23,11)
        if (t["group"], t["shift"]) == ("biped-living", "spacing"):
            assert (p,lost,gained,neither) == (67,25,2,2)


def rewind():
    proof = json.loads((DATA / "rewind.json").read_text())
    for attempt, label, panel in (("old","Original gaps, standard","race"),
                                  ("old","Original gaps, shifted","tour"),
                                  ("earlier","Earlier gaps, standard","race"),
                                  ("earlier","Earlier gaps, shifted","tour"),
                                  ("earlier","Earlier gaps, both courses","both"),
                                  ("earlier","Earlier gaps, tallest final bars only","high")):
        r = proof[attempt][panel]
        row("hurdle-test", label, [r[k] for k in ("attempts","unchanged","best","oracle")])
    assert not proof["passed"]
    assert all(proof["earlier"][s]["choice"] == 10 for s in ("race", "tour", "both"))


def teaching():
    for arm, book, paper in (("early", "Earlier self", "Earlier policy"),
                             ("late", "Later self", "Later policy"),
                             ("ppo", "Continued PPO", "Continue PPO"),
                             ("kl", "PPO + KL", "PPO + KL"), ("copy", "Copy", "Copy")):
        scores = [score("cat-sd1", arm, p) for p in PANELS]
        row("hurdle-test", book, [*(s["finishes"] for s in scores), scores[0]["n"]])
        cells = [f'{s["finishes"]}/{s["n"]}' for s in scores]
        row(None, paper, [cells[0], cells[1], cells[3]])
        assert cells[0] in SHOW.replace(" / ", "/") and cells[0] in STUDY
    old = rows(EXTRAS / "standard/evidence/tables/recovery.csv")
    for arm, book, paper in (
        ("late-ppo","PPO","Ordinary PPO"), ("cautious","Smaller steps","Lower learning rate"),
        ("tether","Tether","Parameter tether"), ("critic","Keep critic","Restored critic"),
        ("historical","Historical","Historical restart"), ("late-copy","Copy","Copy"),
        ("late-anchor","PPO + KL","PPO + KL"), ("late-ppd","PPO + PPD","PPO + PPD"),
    ):
        subset = [t for t in old if t["group"] == "single" and t["method"] == arm
                  and t["panel"] in ("standard","shifted","novel")]
        assert sum(int(t["eligible"]) for t in subset) == 2304
        buckets = [sum(int(t["passed"]) for t in subset if t["bucket"] == category)
                   for category in ("lost","newer","both","neither")]
        total = sum(buckets)
        row("recovery", book, [*(f"{n:,}" for n in buckets), f"{total:,}", f"{100*total/2304:.2f}"])
        row(None, paper, [f"{total:,}", buckets[0]])


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    running()
    hurdles()
    teaching()
    rewind()
    assert len(RAW["holm"]) == 8 and set(RAW["holm"].values()) == {1}
    print("Two-sport tables, matched blocks, transfer counts, recovery controls and teaching examples agree.")
