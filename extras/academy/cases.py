"""Deterministic choice of the separate, outcome-conditioned jury illustrations."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product

from academy.timetable import ARMS

FIELD = ARMS[:5]
GROUPS = ("early_hit", "clean_pair", "two_hits")


def case(x, y):
    if any(r["fall"] >= 0 or r["metres"] < 24 or r["stop"] >= 6000 for r in (x, y)):
        return None
    if x["success"] and y["success"]:
        return "clean_pair"
    if x["hit"] >= 0 and y["hit"] >= 0:
        return "two_hits"
    if (x["success"] and y["hit"] >= 0 and y["stop"] < x["stop"]) or (
        y["success"] and x["hit"] >= 0 and x["stop"] < y["stop"]
    ):
        return "early_hit"
    return None


def verdict(lanes):
    winners = [(r["stop"], i) for i, r in enumerate(lanes) if r["success"]]
    if not winners:
        return "neither"
    at = min(winners)[0]
    return "shared" if all(r["success"] and r["stop"] == at for r in lanes) else str(min(winners)[1])


def focus(lanes):
    marks = [
        (g["hit"], i, j)
        for i, r in enumerate(lanes)
        for j, g in enumerate(r["bars"])
        if g["hit"] >= 0
    ]
    if marks:
        return min(marks)
    lane = 1 if verdict(lanes) == "1" else 0
    return (lanes[lane]["bars"][2]["cross"], lane, 2)


def select(rows, seeds, keys):
    assert len(rows) == len(seeds) * len(keys) * len(FIELD)
    tally = Counter({k: 0 for k in GROUPS})
    examples = {}
    total = 0
    for s, k in product(sorted(seeds), sorted(keys)):
        for i, j in combinations(range(len(FIELD)), 2):
            total += 1
            tag = case(rows[s, k, i], rows[s, k, j])
            if not tag:
                continue
            tally[tag] += 1
            if tag in examples:
                continue
            digest = sha256(f"{s}/{k}/{i}/{j}".encode("ascii")).hexdigest()
            order = (j, i) if int(digest[-1], 16) % 2 else (i, j)
            examples[tag] = dict(question=tag, seed=s, key=k, order=order, code=digest)
    return dict(
        counts=dict(tally), pairs=total, cards=sorted(examples.values(), key=lambda r: r["code"])
    )
