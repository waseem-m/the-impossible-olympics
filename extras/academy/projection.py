"""Run the original exams using only the compact, public deterministic actors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from academy.environment import HOME, OUT, EXAMS
from academy.exam import trial, centres
from academy.examine import SEEDS, PASSKEYS
from academy.export import KEYS, verify, PUBLIC_SEED
from academy.replay import WEEKS, NAMES, prepare, player_template
from academy.signals import DAYS, compare, KEYS as LIGHT_KEYS
from academy.tables import SKILLS
from academy.timetable import ARMS, plan
from academy.train import sha, SLOT


def digest(q):
    return hashlib.sha256(q.tobytes()).hexdigest()


def poses(q):
    # The collision examiner lists every axis from proximal to distal, with
    # the spine first. The stadium expects MuJoCo's -Z to +Z capsule ends.
    # The torso's second endpoint carries the helmet.
    return centres(q)[:, :, ::-1, :]


class Students:
    """Temporarily restore just the six mean tensors in the examiner's input format."""

    def __init__(self, pilot=False, library=None, *, seed=PUBLIC_SEED):
        self.pilot = pilot
        if seed not in SEEDS or (pilot and seed != PUBLIC_SEED):
            raise ValueError("Unknown demonstration student")
        self.seed = 3201 if pilot else seed
        self.race_key = 321000 if pilot else 333001
        self.light_key = 321402 if pilot else LIGHT_KEYS.start
        classroom = seed == PUBLIC_SEED
        location = HOME / ("athletes" if classroom else "graduates")
        self.folder = library or (OUT / "pilot-library" if pilot else location)
        verify(self.folder)
        meta = json.loads((self.folder / "manifest.json").read_text())
        assert meta["group"] == ("rate22" if pilot else "confirm")
        self.rows = {(r["arm"], r["unit"]): r for r in meta["entries"] if r["seed"] == self.seed}
        marks = WEEKS if classroom else (64, 128)
        assert set(self.rows) == {(a, u) for a in ARMS for u in marks}
        self.scale = 1 if pilot else 3
        for (a, u), r in self.rows.items():
            assert r["section"] == f"{a}-{self.seed}-u{u:03}"
            assert r["slot"] == u * self.scale and r["decisions"] == r["slot"] * SLOT

    def __enter__(self):
        self.temp = tempfile.TemporaryDirectory()
        return self

    def __exit__(self, *args):
        self.temp.cleanup()

    def source(self, arm, u):
        row = self.rows[arm, u]
        prefix = row["section"]
        tmp = Path(self.temp.name) / (prefix + ".pt")
        if not tmp.exists():
            with np.load(self.folder / row["file"], allow_pickle=False) as z:
                weights = {k: torch.from_numpy(z[prefix + "/" + k]) for k in KEYS}
            torch.save(weights, tmp)
        proof = {
            k: row[k] for k in ("arm", "seed", "unit", "decisions", "source_sha256", "mean_sha256")
        }
        return tmp, proof

    def instructions(self, unit):
        src, proof = self.source("academy", unit)
        metrics, red, green = compare(src, self.light_key)
        proof.update(
            key=self.light_key, metrics=metrics, red_poses=digest(red), green_poses=digest(green)
        )
        return proof, [(q, poses(q)) for q in (red, green)]

    def run(self, arm):
        src, proof = self.source(arm, 128)
        result, bars, lane = trial(src, "race", self.race_key)
        q = lane.trace[: result["stop"] + 1].copy()
        proof.update(key=self.race_key, metrics=result, bars=bars, poses=digest(q))
        return proof, q, poses(q)

    def check_tape(self, tag):
        arm, unit, skill = tag.split("/")
        src, proof = self.source(arm, int(unit))
        _, record = prepare((tag, src, skill, self.race_key))
        record["src"] = proof["source_sha256"]
        return record


def read_csv(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def commands(students, proofs, folder=None):
    """Validate demonstration outcomes against every published command cell."""
    pilot = students.pilot
    folder = folder or (OUT / "signals-test" if pilot else HOME / "evidence/signals")
    meta = json.loads((folder / "audit.json").read_text())
    assert meta["group"] == ("rate22" if pilot else "confirm")
    assert meta["hashes"]["starts.csv"] == sha(folder / "starts.csv")
    seeds = (3201, 3202) if pilot else SEEDS
    keys = range(321402, 321408) if pilot else LIGHT_KEYS
    rows = [r for r in read_csv(folder / "starts.csv") if r["arm"] == "academy"]
    assert len(rows) == len(seeds) * len(keys) * len(DAYS)
    by_key = {(int(r["seed"]), int(r["unit"]), int(r["key"])): r for r in rows}
    totals = []
    for u, proof in zip(DAYS, proofs, strict=True):
        parts = [by_key[s, u, k] for s in seeds for k in keys]
        chosen = by_key[students.seed, u, students.light_key]
        assert proof["unit"] == u and proof["key"] == students.light_key
        for k, v in proof["metrics"].items():
            if isinstance(v, str):
                assert v == chosen[k]
            else:
                assert abs(float(chosen[k]) - v) < 1e-7
        assert all(int(x["both"]) == int(x["red"]) * int(x["green"]) for x in parts)
        totals.append({k: sum(int(x[k]) for x in parts) for k in ("red", "green", "both")})
    return dict(seeds=len(seeds), starts=len(keys), units=DAYS, counts=totals)


def graduation(pilot=False, source=None):
    if pilot:
        rows = read_csv(OUT / "eval22.csv")
        values = {(r["arm"], int(r["seed"]), int(r["key"])): int(r["success"]) for r in rows}
        seeds, keys = (3201, 3202), range(321000, 321024)
    else:
        seeds, keys = SEEDS, PASSKEYS
        with np.load(source or HOME / "evidence/confirm.npz", allow_pickle=False) as z:
            assert list(z["arms"]) == list(ARMS) and list(z["skills"]) == list(SKILLS)
            a = z["exam"]
            r = a[(a["unit"] == 128) & (a["skill"] == SKILLS.index("race"))]
        values = {(ARMS[x["arm"]], int(x["seed"]), int(x["key"])): int(x["success"]) for x in r}
        assert len(r) == len(values)
    assert len(values) == len(ARMS) * len(seeds) * len(keys)
    counts = {NAMES[a]: [sum(values[a, s, k] for k in keys) for s in seeds] for a in ARMS}
    return dict(seeds=len(seeds), starts=len(keys), counts=counts)


def winners(proofs):
    legal = [(r["metrics"]["finish"], NAMES[r["arm"]]) for r in proofs if r["metrics"]["success"]]
    if not legal:
        return [], None
    tick = min(t for t, _ in legal)
    return [name for t, name in legal if t == tick], tick


def ruling(bar, tick, stop):
    if 0 <= bar["hit"] <= tick:
        return "hit"
    if bar["jump"] and tick >= max(bar["check"], bar["passed"]):
        return "clear"
    if tick >= stop:
        return "miss"
    return None


def verify_classroom(path, students):
    """Extract only the JSON, simulate every tape again and compare even compressed poses."""
    template = player_template("classroom.html.in")
    left, right = template.split("ACADEMY_DATA")
    html = path.read_text()
    assert html.startswith(left) and html.endswith(right)
    material = json.loads(html[len(left) : -len(right)])
    expected = {f"{a}/{u}/{task}" for a in ARMS for u in WEEKS for task in EXAMS}
    assert set(material["tapes"]) == expected and material["names"] == NAMES
    assert material["pilot"] == students.pilot and material["slots"] == 128 * students.scale
    assert material["weeks"] == WEEKS and material["seed"] == students.seed
    assert material["start"] == students.race_key
    assert material["orders"] == {a: plan(a, students.seed) for a in ARMS}
    for title, receipt in material["tapes"].items():
        assert students.check_tape(title) == receipt, title
    print(len(expected), "tapes reproduced with public actors", sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--library", type=Path)
    options = parser.parse_args()
    with Students(options.pilot, options.library) as catalog:
        verify_classroom(options.page, catalog)
