"""Separate, read-only three-arm comparison of complete matched checkpoint panels."""
import argparse
from hashlib import sha256
from statistics import mean
from time import sleep

from earth_dx.report import LOG, PAIRS, ROOT, SEEDS, collect, read

C_ROOT = ROOT.with_name("earth-dx099-v1")
AGES = (150, 750, 1500, 2250, 3000)


def validate_recipe(b, c):
    """The two displacement arms may differ only in discount and wrapper provenance."""
    assert b["study"] == "earth-dx-v1" and b["setup"]["gamma"] == 1
    assert b["reward"] == "x_after - x_before" and b["parent"] is None
    assert b["rounds"] == 3000 and tuple(b["measures"]) == AGES
    assert b["keys"] == list(range(91030100, 91030124))
    version = c["implementation"]["earth_dx/discount.py"]
    expected = dict(b, study="earth-dx099-v1", setup=dict(b["setup"], gamma=.99),
                    implementation={**b["implementation"], "earth_dx/discount.py": version})
    assert expected == c


def aligned(races, reference):
    assert len(races) == len(reference) == 24
    assert [(r["key"], r["start"]) for r in races] == [(r["key"], r["start"]) for r in reference]
    assert all(r["event"] == "earth" and r["applied"] == [r["commands"], 0, 0, 0]
               and (not r["survive"] or r["commands"] == 2500) for r in races)


def load_rows(b_root=ROOT, c_root=C_ROOT):
    original, b_done = collect(b_root)
    rows, c_done = {}, []
    for age, seed, _ in original:
        b, c = b_root / str(seed), c_root / str(seed)
        x, y = [folder/f"block-{age:04d}" for folder in (b, c)]
        if not (y/"earth.json").exists():
            continue
        spec = read(c / "origin.json")
        validate_recipe(read(b / "origin.json"), spec)
        info = read(y/"complete.json")
        assert info["epoch"] == age and info["totals"]["used"] == [age*3000, 0, 0, 0]
        assert info["totals"]["poses"] == read(x/"complete.json")["totals"]["poses"]
        data = read(y/"earth.json")
        assert data["identity"] == dict(seed=seed, age=age, arm="dx99", protocol=spec,
                                         actor=info["files"]["policy.pt"])
        group = {"B": read(x/"earth.json")["races"], "C": data["races"]}
        aligned(group["C"], group["B"])
        if seed in PAIRS:
            controls = b_root/"controls"/str(seed)
            assert read(controls/"manifest.json")["archive_origin"]["setup"] == spec["setup"]
            group["A"] = read(controls/"early.json" if age == AGES[0] else x/"t1.json")["races"]
            aligned(group["A"], group["B"])
        rows[age, seed] = group
        if age == AGES[-1] and (c/"done.json").exists():
            done = read(c/"done.json")
            assert done["origin"] == sha256((c/"origin.json").read_bytes()).hexdigest()
            assert done["final"] == info and done["samples"] == 9_000_000
            c_done.append(seed)
    return rows, len(b_done) == len(c_done) == len(SEEDS)


def metrics(races):
    return mean(r["metres"] for r in races), sum(r["survive"] for r in races)


def contrast(groups, left, right):
    diff, pace = [], []
    for group in groups:
        a, b = group[left], group[right]
        diff.append(metrics(a)[0] - metrics(b)[0])
        joint = [(x["metres"]-y["metres"])/20 for x, y in zip(a, b, strict=True)
                 if x["survive"] and y["survive"]]
        if len(joint) >= 20:
            pace.append(mean(joint))
    speed = f"{mean(pace):+.3f}" if len(pace) == len(groups) else "—"
    return f"{mean(diff):+.2f} m | {sum(x>0 for x in diff)}/{len(diff)} | {speed}"


def render(rows, complete):
    out = ["| Setting | A · Historical T1 | B · Undiscounted displacement | C · Discounted displacement |",
           "|---|---|---|---|",
           "| Reward | Speed + healthy bonus − effort | Displacement only | Displacement only |",
           "| Discount γ | 0.99 | 1.0 | 0.99 |",
           "| Training budget per seed | 9M decisions | 9M decisions | 9M decisions |",
           "| Seeds shared by A, B and C | 3 | 3 | 3 |",
           "| Additional seeds shared by B and C | — | 2 | 2 |",
           "", "## Earth Biped · matched results", "", "All three groups train from scratch.",
           "", "The primary endpoint is 9M decisions. Each cell shows mean metres across all "
           "attempts and upright finishes over 20 seconds. Each seed uses 24 common starts. "
           "Pace is withheld unless every pair has at least 20 joint finishes.", "",
           "**Final**" if complete else "**In progress**", "",
           "| Decisions | Seeds | A | B | C |", "|---:|---|---:|---:|---:|"]
    comparisons, individuals = [], []
    for age in AGES:
        for seed in SEEDS:
            if (age, seed) in rows:
                group = rows[age, seed]
                cells = []
                for label in "ABC":
                    if label in group:
                        m, up = metrics(group[label])
                        cells.append(f"{m:.2f} m · {up}/24")
                    else:
                        cells.append("—")
                individuals.append(f"| {age*3000:,} | {seed} | " + " | ".join(cells) + " |")
        for cohort, contrasts in ((PAIRS, ("CA", "BA")), (SEEDS, ("CB",))):
            if not all((age, seed) in rows for seed in cohort):
                continue
            groups = [rows[age, s] for s in cohort]
            cells = []
            for label in "ABC":
                if label == "A" and cohort != PAIRS:
                    cells.append("—")
                    continue
                m, up = zip(*(metrics(g[label]) for g in groups))
                cells.append(f"{mean(m):.2f} m · {sum(up)}/{24*len(groups)}")
            out.append(f"| {age*3000:,} | {cohort[0]}–{cohort[-1]} | " + " | ".join(cells) + " |")
            for a, b in contrasts:
                comparisons.append(f"| {age*3000:,} | {a} − {b} | {contrast(groups, a, b)} |")
    return "\n".join(out + ["", "C − A changes reward only. C − B changes discount only. "
                            "B − A changes both. Only complete cohorts enter the comparisons.", "",
                            "| Decisions | Contrast | Δ distance | Seeds farther | Δ pace m/s |",
                            "|---:|---|---:|---:|---:|", *comparisons, "", "## By seed", "",
                            "| Decisions | Seed | A | B | C |", "|---:|---:|---:|---:|---:|",
                            *individuals, ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        rows, complete = load_rows()
        text = render(rows, complete)
        if not args.watch:
            print(text, end="")
            return
        if text != previous:
            LOG.mkdir(parents=True, exist_ok=True)
            tmp = LOG / "ABC.tmp"
            tmp.write_text(text)
            tmp.replace(LOG/"ABC.md")
            previous = text
        if complete:
            return
        sleep(20)


if __name__ == "__main__":
    main()
