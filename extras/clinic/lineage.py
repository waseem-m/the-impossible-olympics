"""Reconstruct the visitor at exactly the Academy expenditure without altering the original run."""
import argparse
import csv
import json
from pathlib import Path
from practice import train, sha
from extra_meet import manifest, CLASSROOM

PRIOR = 8_650_752
MATCH = 12_582_912
DELTA = 4096
RID = (MATCH-PRIOR)//DELTA
CHECKS = tuple(range(0,1793,128))


def verify_cost():
    cost = Path(__file__).resolve().parents[1] / "results/ledger/cost.csv"
    with cost.open() as f:
        (r,) = [r for r in csv.DictReader(f) if r["trial"] == "cadence/long"]
    assert int(r["ancestry_decisions"]) - int(r["decisions"]) == PRIOR
    assert RID == 960 and PRIOR + DELTA * RID == MATCH
    assert int(r["rounds"]) == 1792 and int(r["decisions"]) == 1792 * DELTA
    return r["parent_chain"]


def provenance(source):
    verify_cost()
    ref = source / "results/cadence/long"
    cfg = manifest()["runners"]["walkRace"]
    data = json.loads((ref / "config.json").read_text())
    assert data["cfg"] == cfg["cfg"]
    assert sha(ref / "1280.pt") == cfg["sha256"] == sha(CLASSROOM / cfg["file"])
    assert data["parent"] == sha(source / data["cfg"]["init"])
    assert sha(ref / "0.pt") == data["initial"]
    return ref, data


def compare(old, new):
    ref = json.loads((old / "config.json").read_text())
    copy = json.loads((new / "config.json").read_text())
    for key in ("initial","parent","args","net","optimizer","torch","mujoco","sb3","numpy","gym","steps"):
        assert ref[key] == copy[key], key
    assert sha(new / "first.json") == sha(old / "first.json")
    for k in CHECKS:
        assert sha(old / f"{k}.pt") == sha(new / f"{k}.pt"), k
    with (old / "progress.csv").open() as f, (new / "progress.csv").open() as g:
        left, right = list(csv.DictReader(f)), list(csv.DictReader(g))
        assert len(left) == len(right) == 1792
        for i,(a,b) in enumerate(zip(left, right)):
            del a["wall"], b["wall"]
            assert a == b, i
    return dict(parent=ref["parent"], policy_at_match=sha(new / "960.pt"), round=RID,
                steps=MATCH, reproduction_decisions=copy["steps"], first=sha(old / "first.json"),
                duplicate_rounds=len(right), chain=verify_cost(), snapshots={k:sha(new/f"{k}.pt") for k in CHECKS})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="Original local extras folder with the specialist study")
    p.add_argument("dest", type=Path, help="New isolated development folder")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    old, info = provenance(a.source)
    folder = a.dest / "cadence/long"
    assert not folder.resolve().is_relative_to(a.source.resolve())
    if not a.verify_only:
        assert not folder.exists()
        # Leave the complete annealing schedule in place. Save more often.
        recipe = dict(info["cfg"], interval=64, init=str((a.source / info["cfg"]["init"]).resolve()))
        train(("cadence/long",recipe), archive=a.dest)
    result = compare(old, folder)
    if not a.verify_only:
        with (a.dest / "lineage.json").open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    assert json.loads((a.dest / "lineage.json").read_text()) == json.loads(json.dumps(result))
    print("Exact repeated chain", MATCH, result["policy_at_match"])
