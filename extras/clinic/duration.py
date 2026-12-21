"""Test the short screen's very different leaders at a longer practice budget."""
from argparse import ArgumentParser
import json
from pathlib import Path
from clinic.train import PILOT, PARENTS, Recipe, run, name
from clinic.score import grade, SCREEN

ARMS = {k: PILOT[k] for k in ("practice", "both", "wide")}
ARMS["gentle"] = Recipe(True, True, noise=.04, rate=.000022)
MARKS = (0, 16, 32, 64, 96)


def verify_prefix(screen, root):
    def weights(folder, parent, arm):
        return json.loads((folder / name("academy", parent, arm) / "complete.json").read_text())["weights"]
    for s in PARENTS:
        for a in ARMS.keys() & PILOT.keys():
            assert weights(screen, s, a).items() <= weights(root, s, a).items()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", type=Path, help="Grade and verify these short-screen prefixes")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.check:
        verify_prefix(a.check, a.root)
        grade(a.root, a.root / "grades", ["academy"], PARENTS, ARMS, MARKS, SCREEN, 620000, a.workers)
    else:
        run(a.root, ["academy"], PARENTS, ARMS, MARKS, 620000, a.workers)
