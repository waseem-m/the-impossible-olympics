"""Locate the first geometric intersection in Spring 960's existing practice attempts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from academy.analysis import save
from academy.environment import layout
from academy.exam import TICK, RADII, first, geometry
from academy.train import sha
from geometry import distance
from running import WALK_GEOMS
from teacher import last_bar as b, relay as r

HERE = r.HERE/"evidence/approach"


def impact(axes, t, where, height):
    if t < 0:
        return dict(piece="", role="", at_mm="", torso_gap="", foot_gap="")
    d = distance(axes[t:t+1], RADII, where, height)[0]
    k = int(d.argmin())
    feet = axes[t, [3, 6], :, 0].mean(axis=1)
    role = "body"
    if k:
        side = int(k > 3)
        role = "leading" if side == int(np.argmax(feet)) else "trailing"
    return dict(piece=WALK_GEOMS[k], role=role, at_mm=round(1000*d[k], 4),
                torso_gap=round(where-axes[t, 0, :, 0].mean(), 5),
                foot_gap=round(abs(feet[0]-feet[1]), 5))


def one(task, key, original):
    row, (q, x, u) = r.race(key, task, lambda data: b.action("960", data), record=True)
    for f in ("success", "stop", "prefix", "hit", "trace", "actions"):
        assert str(row[f]) == original[f]
    axes, base, on, edge = geometry(q)
    passed = row["prefix"]
    where, height = layout(task, key)[2]
    # Compute intersections independently of the official contact bit.
    d = distance(axes, RADII, where, height)
    first_overlap = first(d.min(1) < -1.e-9)
    hit = row["hit"] if passed >= 2 else -1
    check = first(q[:, 0] >= where-1.)
    approach = first(q[:, 0] >= where-3.6)
    def read(t, field):
        return "" if t < 0 else round(float(field[t]), 5)
    return dict(skill=task, key=key, prefix=passed, legal=row["success"], cm=round(100*height),
                hit=hit, overlap=first_overlap, fall=row["fall"], near=check,
                approach=approach, torso=read(check, q[:, 1]), gap=read(check, base),
                tilt=read(check, q[:, 2]), limit=x[min(len(x)-1, max(0, check//4)),17] if check>=0 else "",
                **impact(axes, hit, where, height), steps=len(u), trace=row["trace"])


def records(dest):
    start, cpu = monotonic(), process_time()
    b.verify()
    previous = {(x["skill"], int(x["key"])): x for x in r.rows(b.DEST/"attempts.csv") if x["method"]=="960"}
    dest.mkdir(parents=True, exist_ok=False)
    rows = [one(s, k, previous[s, k]) for s,k in b.jobs(False)]
    save(dest/"practice.csv", rows)
    doc = dict(source=sha(Path(__file__)), original=sha(b.DEST/"receipt.json"),
               data=sha(dest/"practice.csv"), wall=monotonic()-start, cpu=process_time()-cpu)
    (dest/"receipt.json").write_text(json.dumps(doc, indent=2)+"\n")


def review(dest):
    doc = r.read(dest/"receipt.json")
    assert doc["original"] == sha(b.DEST/"receipt.json") and doc["source"] == sha(Path(__file__))
    assert doc["data"] == sha(dest/"practice.csv")
    rows = r.rows(dest/"practice.csv")
    assert [(x["skill"],int(x["key"])) for x in rows] == b.jobs(False)
    cases = [x for x in rows if int(x["hit"])>=0]
    for x in cases:
        assert abs(int(x["hit"])-int(x["overlap"])) <= 2 and float(x["at_mm"]) < 20
    print(len(cases), "first contacts", Counter((x["role"], x["piece"]) for x in cases))
    print("cm, cleared first two, finished")
    for cm in sorted({x["cm"] for x in rows}):
        group = [x for x in rows if x["cm"]==cm and int(x["prefix"])>=2]
        print(cm, len(group), sum(int(x["legal"]) for x in group))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    if a.run:
        records(a.run)
    review(a.run or HERE)
