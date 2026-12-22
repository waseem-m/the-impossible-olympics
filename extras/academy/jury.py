"""Create or verify the separate, outcome-selected 'You be the judge' quiz."""

from argparse import ArgumentParser
import base64
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from academy.cases import FIELD, focus, select, verdict
from academy.environment import HOME, OUT
from academy.exam import trial, centres, RADII
from academy.examine import PASSKEYS, SEEDS
from academy.projection import Students, digest, read_csv
from academy.replay import NAMES, art, player_template
from academy.train import sha
from extra_meet import plain

FIELDS = ("seed", "key", "stop", "metres", "success", "hit", "fall", "jumps", "prefix")
PILOT = (3201, 3202)


def records(pilot=False):
    rows = {}
    if pilot:
        keys = range(321000, 321024)
        for row in read_csv(OUT / "eval22.csv"):
            if row["arm"] in FIELD:
                keep = {k: float(row[k]) if k == "metres" else int(row[k]) for k in FIELDS}
                rows[keep["seed"], keep["key"], FIELD.index(row["arm"])] = keep
        return rows, PILOT, keys
    with np.load(HOME / "evidence/confirm.npz", allow_pickle=False) as data:
        table = data["exam"]
        assert tuple(data["arms"][: len(FIELD)]) == FIELD and tuple(data["seeds"]) == SEEDS
        race = list(data["skills"]).index("race")
        main = table[(table["skill"] == race) & (table["unit"] == 128) & (table["arm"] < len(FIELD))]
        for r in main:
            rows[int(r["seed"]), int(r["key"]), int(r["arm"])] = {k: r[k].item() for k in FIELDS}
        assert len(rows) == len(main)
    return rows, SEEDS, PASSKEYS


def cast(pilot):
    bank, seeds, keys = records(pilot)
    questions = select(bank, seeds, keys)
    assert questions["cards"], "No prespecified examples. Skip the supplementary quiz."
    anchors = []
    with ExitStack() as stack:
        people = {}
        for c in questions["cards"]:
            seed, key = c["seed"], c["key"]
            if not pilot and seed not in people:
                people[seed] = stack.enter_context(Students(seed=seed))
            lanes = []
            initial = None
            for i in c["order"]:
                name = FIELD[i]
                if pilot:
                    path = OUT / "rate22" / f"{name}-{seed}" / "128.pt"
                    proof = {"arm": name, "seed": seed, "unit": 128, "source_sha256": sha(path)}
                else:
                    path, proof = people[seed].source(name, 128)
                assert (proof["arm"], proof["seed"], proof["unit"]) == (name, seed, 128)
                result, bars, e = trial(path, "race", key)
                state = e.trace[: result["stop"] + 1].copy()
                assert state.shape == (result["stop"] + 1, 9) and np.isfinite(state).all()
                assert all(
                    plain(result[k]) == v for k, v in bank[seed, key, i].items() if k != "seed"
                )
                assert int(all(b["jump"] for b in bars)) == result["success"] and len(bars) == 3
                if initial is not None:
                    assert np.array_equal(state[0], initial)
                else:
                    initial = state[0]
                # Little-endian IEEE doubles at every 2 ms pose, including the stopping sample.
                encoded = base64.b64encode(state.astype("<f8", copy=False).tobytes()).decode("ascii")
                rebuild = np.frombuffer(base64.b64decode(encoded), dtype="<f8").reshape(-1, 9)
                assert np.array_equal(rebuild, state)
                axes = centres(state)
                refs = np.unique(
                    np.r_[
                        np.arange(0, len(state), 50),
                        len(state) - 1,
                        [v for b in bars for v in (b["hit"], b["cross"]) if v >= 0],
                    ]
                )
                anchors.append(
                    dict(index=len(anchors), indices=refs.tolist(), axes=axes[refs].tolist())
                )
                lanes.append(
                    dict(
                        name=NAMES[name],
                        **proof,
                        trace=digest(state),
                        **result,
                        bars=bars,
                        poses=encoded,
                    )
                )
            c.update(lanes=lanes, answer=verdict(lanes), focus=focus(lanes))
    return plain(dict(**questions, pilot=pilot, radii=RADII.tolist())), anchors


def card(output, pilot, verify, qa):
    questions, anchors = cast(pilot)
    info = plain(questions)
    for row in info["cards"]:
        for lane in row["lanes"]:
            lane.pop("poses")
    assert all(r.get("poses") for c in questions["cards"] for r in c["lanes"])
    template = player_template("jury.html.in")
    assert template.count("ACADEMY_JURY") == 1
    payload = json.dumps(dict(**questions, **art()), allow_nan=False, separators=(",", ":"))
    page = template.replace("ACADEMY_JURY", payload)
    output.mkdir(parents=True, exist_ok=True)
    html = output / "Jury.html"
    log = output / "Jury.json"
    if verify:
        assert html.read_text() == page and json.loads(log.read_text()) == info
    else:
        if html.exists() or log.exists():
            raise FileExistsError("Use a fresh directory or --verify")
        with html.open("x") as f:
            f.write(page)
        with log.open("x") as f:
            json.dump(info, f, indent=2, allow_nan=False)
            f.write("\n")
    if qa:
        with qa.open("x") as f:
            json.dump(anchors, f, allow_nan=False, separators=(",", ":"))
    print(
        "Pilot" if pilot else "Exhibition",
        questions["pairs"],
        "pairs",
        questions["counts"],
        sha(html),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--qa", type=Path)
    args = p.parse_args()
    if args.pilot and args.folder.resolve() == (HOME / "classroom").resolve():
        p.error("Keep the pilot separate")
    card(args.folder, args.pilot, args.verify, args.qa)
