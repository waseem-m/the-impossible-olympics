"""Summarize committed Earth receipts. No policy imports or training entry point."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import sleep

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "results/artifacts/earth-dx-v1"
LOG = HERE / "logs/earth-dx-v1"
SEEDS = tuple(range(86201, 86206))
PAIRS = SEEDS[:3]


def read(p):
    return json.loads(p.read_text())


def collect(root):
    results, finished = [], []
    starts = None
    for seed in SEEDS:
        folder = root / str(seed)
        if not (folder / "origin.json").exists():
            continue
        spec = read(folder / "origin.json")
        assert spec["seed"] == seed and spec["study"] == "earth-dx-v1"
        done = (folder / "done.json").exists()
        for age in spec["measures"]:
            path = folder / f"block-{age:04d}"
            paired = seed in PAIRS
            control = root / "controls" / str(seed)
            old = control / "early.json" if age == spec["measures"][0] else path / "t1.json"
            if not (path / "earth.json").exists() or (paired and not old.exists()):
                assert not done
                continue
            receipt = read(path / "complete.json")
            data = read(path / "earth.json")
            assert receipt["epoch"] == age
            assert data["identity"]["actor"] == receipt["files"]["policy.pt"]
            arms = [("dx", data)]
            if paired:
                manifest = read(control / "manifest.json")
                assert manifest["new_origin"] == spec
                source = manifest["ages"][str(age)]
                assert source["poses"] == receipt["totals"]["poses"]
                baseline = read(old)
                assert baseline["identity"]["actor"] == source["actor"]
                arms.append(("T1", baseline))
            values = {}
            for arm, score in arms:
                identity, races = score["identity"], score["races"]
                assert identity["protocol"] == spec and identity["arm"] == arm
                assert identity["seed"] == seed and identity["age"] == age
                assert [r["key"] for r in races] == spec["keys"]
                assert len(races) == 24 and len(set(spec["keys"])) == 24
                assert all(r["event"] == "earth" and r["applied"] == [r["commands"], 0, 0, 0]
                           and (not r["survive"] or r["commands"] == 2500) for r in races)
                current = [r["start"] for r in races]
                if starts is None:
                    starts = current
                assert current == starts
                values[arm] = (mean(r["metres"] for r in races), sum(r["survive"] for r in races))
            if paired:
                values["joint"] = [(a["metres"]-b["metres"])/20 for a, b in
                                   zip(data["races"], baseline["races"], strict=True)
                                   if a["survive"] and b["survive"]]
            results.append((age, seed, values))
        if done:
            end = read(folder / "done.json")
            assert end["origin"] == hashlib.sha256((folder / "origin.json").read_bytes()).hexdigest()
            assert end["final"] == receipt and end["samples"] == 9_000_000
            finished.append(seed)
    return sorted(results), finished


def paired_summary(results):
    rows = []
    for age in sorted({i for i, _, _ in results}):
        pairs = {s: v for i, s, v in results if i == age and s in PAIRS}
        if set(pairs) != set(PAIRS):
            continue
        a, b = [[v[arm] for v in pairs.values()] for arm in ("dx", "T1")]
        dx, ref = [mean(x[0] for x in group) for group in (a, b)]
        wins = sum(x[0] > y[0] for x, y in zip(a, b, strict=True))
        survived, old = [sum(x[1] for x in group) for group in (a, b)]
        joint = [v["joint"] for v in pairs.values()]
        speed = "—"
        if all(len(x) >= 20 for x in joint):
            speed = f"{mean(mean(x) for x in joint):+.3f}"
        rows.append(f"| {age*3000:,} | {dx:.2f} | {ref:.2f} | {dx-ref:+.2f} | {wins}/3 | "
                    f"{survived}/72 | {old}/72 | {speed} |")
    return rows


def render(results, finished):
    lines = ["# Biped on Earth · displacement only", "",
             f"**{len(finished)}/5 complete.** Each checkpoint uses the same 24 fresh Earth starts. "
             "Distance includes falls. Upright counts full 20-second runs.",
             "", "The first three seeds also have archived T1 controls. "
             "Reward and discount both change. This is an exploratory comparison.",
             "", "## Three matched seeds · 86201–86203", "",
             "Only complete trios enter this table. The primary endpoint is 9M decisions. "
             "Pace compares the same starts where both runners stayed up for 20 seconds. "
             "It requires at least 20 such starts in each pair.", "",
             "| Decisions | New m | T1 m | Δ m | Seeds farther | New upright | T1 upright | Δ pace m/s |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|",
             *paired_summary(results), "", "## Individual runs · 86204 and 86205 have no T1 pair", "",
             "| Decisions | Seed | Mean m | Upright / 24 | T1 mean m | T1 upright / 24 | Δ m |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for age, seed, values in results:
        metres, upright = values["dx"]
        pair = "— | — | —"
        if "T1" in values:
            ref, survived = values["T1"]
            pair = f"{ref:.2f} | {survived} | {metres-ref:+.2f}"
        lines.append(f"| {age*3000:,} | {seed} | {metres:.2f} | {upright} | {pair} |")
    if len(finished) == len(SEEDS):
        final = [v for age, _, v in results if age == 3000]
        assert len(final) == len(SEEDS)
        lines += ["", f"Median seed distance at 9M is {median(v['dx'][0] for v in final):.2f} m. "
                  f"Mean paired change over the three T1 controls is "
                  f"{mean(v['dx'][0]-v['T1'][0] for v in final if 'T1' in v):+.2f} m."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        data, complete = collect(ROOT)
        text = render(data, complete)
        if not args.watch:
            print(text, end="")
            return
        if text != previous:
            LOG.mkdir(exist_ok=True, parents=True)
            tmp = LOG / "RESULTS.tmp"
            tmp.write_text(text)
            tmp.replace(LOG / "RESULTS.md")
            previous = text
        if len(complete) == len(SEEDS):
            return
        sleep(20)


if __name__ == "__main__":
    main()
