"""Compact cost and pairing record for the short screen and its extension."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from academy.analysis import save
from academy.train import sha, SLOT
from memory.grade import check
from memory.train import PILOT, PILOT_SEEDS
from memory.screen import select
from memory.stock import check as verify_stock

HERE = Path(__file__).parent / "evidence/pilots"


def pack(path, out):
    accounts, changes = [], []
    for seed in PILOT_SEEDS:
        early = check(path / "pilot", PILOT, seed, 60)
        full = check(path / "pilot84", PILOT, seed, 84)
        for a, w in PILOT.items():
            assert early[a]["marks"].items() <= full[a]["marks"].items()
            for slot, row in [(60, early[a]), (84, full[a])]:
                accounts.append(dict(seed=seed, arm=a, weight=w, slot=slot,
                                     actions=sum(row["decision_counts"].values()),
                                     seconds=row["seconds"], cpu=row["cpu"], teacher=row["teacher"],
                                     bank=row["bank"], stream=row["draws"], rows=row["reads"],
                                     at60=row["marks"]["60"], final=row["marks"][str(slot)]))
        with (path / f"pilot84/grades/{seed}-drift.csv").open() as f:
            changes.extend(csv.DictReader(f))
    assert verify_stock(path / "stock", path / "pilot") == json.loads((out / "stock-check.json").read_text())
    for label, slot in (("pilot", 60), ("pilot84", 84)):
        assert sha(path / f"{label}/grades/pilot.csv") == sha(out / f"slot{slot}.csv")
    save(out / "cost.csv", accounts)
    save(out / "drift.csv", changes)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(path):
    accounts = rows(path / "cost.csv")
    stock = json.loads((path / "stock-check.json").read_text())
    assert len(accounts) == len(PILOT_SEEDS)*len(PILOT)*2
    total = 0
    for seed in PILOT_SEEDS:
        group = [a for a in accounts if int(a["seed"]) == seed]
        assert len({r["bank"] for r in group}) == len({r["teacher"] for r in group}) == 1
        for length in (60, 84):
            tranche = [a for a in group if int(a["slot"]) == length]
            assert {r["arm"] for r in tranche} == set(PILOT)
            assert len({r["stream"] for r in tranche}) == 1
            for row in tranche:
                assert int(row["actions"]) == length*SLOT
                assert int(row["rows"]) == (length-12)*16*56*64
                assert float(row["weight"]) == PILOT[row["arm"]]
                total += length*SLOT
        for a in PILOT:
            first, second = sorted((r for r in group if r["arm"] == a), key=lambda r:r["slot"])
            assert first["final"] == first["at60"] == second["at60"]
            if a == "plain":
                (original,) = [x for x in stock if x["seed"] == seed]
                assert first["final"] == original["final"] and original["decisions"] == 60*SLOT
                total += original["decisions"]
    for unit, file in ((20, "selection"), (28, "selected")):
        table = rows(path / f"slot{unit*3}.csv")
        result = select(table, unit)
        assert result == json.loads((path / f"{file}.json").read_text())
        assert result["weight"] == (None if unit == 20 else 30.)
    assert total == (8*(60+84)+2*60)*SLOT
    print("Pilot decisions including all repeated fits and stock checks", total)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--pack", type=Path)
    p.add_argument("--folder", type=Path, default=HERE)
    args = p.parse_args()
    if args.pack:
        pack(args.pack, args.folder)
    verify(args.folder)
