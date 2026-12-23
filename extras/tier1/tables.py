"""Derive human-readable score, pairing and uncertainty tables from fixed score packets."""
import argparse
import csv
from collections import Counter
import hashlib
from io import StringIO
import json
from pathlib import Path
import numpy as np

from tier1.readout import COHORTS, HOME, P, unpack, compute
from tier1.verify import verify


def transfers(packet):
    """Which starts changed verdict? Diagnostic only. No additional selection or tests."""
    for entry in packet["records"]:
        block, method = entry["seed"], entry["arm"]
        paired = {(x["key"], x["panel"]): x for x in entry["rows"] if x["panel"] in P}
        keys = sorted({k for k, p in paired})
        assert len(keys) == 96 and len(paired) == 4*len(keys)
        for panel in P[1:]:
            swap, gaps = Counter(), []
            for k in keys:
                first, changed = paired[k, "ordinary"], paired[k, panel]
                assert first["start"] == changed["start"]
                a, b = (bool(v["legal"]) for v in (first, changed))
                swap[a, b] += 1
                if a and b:
                    gaps.append(changed["time"]-first["time"])
            yield dict(group=packet["body"]+"-"+packet["study"], arm=method, block=block, shift=panel,
                       preserved=swap[1, 1], lost=swap[1, 0], gained=swap[0, 1], neither=swap[0, 0],
                       matched_success_delta_s=float(np.mean(gaps)) if gaps else None)


def tidy(rows):
    out, labels = StringIO(), list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(out, labels, lineterminator="\n")
    w.writeheader()
    for row in rows:
        def cell(x):
            if isinstance(x, float):
                assert np.isfinite(x)
                return format(x, ".9g")
            if isinstance(x, (dict, list)):
                return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
            return x
        w.writerow({k:cell(v) for k,v in row.items()})
    return out.getvalue().encode()


def outputs(folder, cohorts):
    digest = {}
    for name in cohorts:
        fp = folder / (name+".json.gz")
        digest[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    results = compute(folder, cohorts)
    verify(folder, results)
    levels, contrasts, rivals, shifts, gates, drills = [], [], [], [], [], []
    for name in cohorts:
        data, report = unpack(folder, name), results[name]
        sprint = data["study"] == "running"
        if sprint:
            for block in data["blocks"]:
                choice = data["choices"][str(block)]
                for candidate in choice["ranked"]:
                    gates.append(dict(group=name, block=block, selected=choice["chosen"], **candidate))
        else:
            shifts.extend(transfers(data))
        for m, categories in report["levels"].items():
            for category, values in categories.items():
                for block, stats in values.items():
                    levels.append(dict(group=name, arm=m, panel=category, block=block, **stats))
        slots = {v:k for k,v in report["primary"].items() if v}
        for label, info in report["effects"].items():
            tag = name+"/"+slots[label] if label in slots else ""
            contrasts.append(dict(group=name, contrast=label, slot=tag,
                                  holm=results.get("holm",{}).get(tag), **info))
        for slot, label in report["primary"].items():
            if label is None:
                tag = name+"/"+slot
                contrasts.append(dict(group=name, contrast="ineligible", slot=tag,
                                      holm=results.get("holm",{}).get(tag)))
        rival = report["rival"]
        if rival:
            for i, key in enumerate(rival["blocks"]):
                levels_by_block = {k: rival[k][i] for k in
                    ("random","fixed","reassigned","learned","hand","ascending","clock",
                     "at_risk_counts","choices","practice_optimum","clock_actions") if k in rival}
                drills.append(dict(group=name, block=key, **levels_by_block,
                                   common_survivors=rival["opportunities"][i]))
            for x in ("fixed","reassigned"):
                rivals.append(dict(group=name, comparator=x, jointly_passes=rival["passes"],
                                   **rival["benefit_"+x]))
    files = {f+".csv":tidy(rows) for f,rows in (("scores",levels),("comparisons",contrasts),
             ("transfers",shifts),("rivals",rivals),("challenges",drills),("parents",gates)) if rows}
    for f, obj in [("digest",digest),("results",results)]:
        files[f+".json"] = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    return files


def write(files, target, check):
    if not check:
        target.mkdir(exist_ok=True, parents=True)
    for name, data in files.items():
        path = target/name
        if not path.exists() and not check:
            with path.open("xb") as f:
                f.write(data)
        if path.read_bytes() != data:
            raise ValueError(f"Unexpected {name}. Use a fresh output directory to compare.")
    print("Verified",len(files),"derived files in",target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HOME/"scores")
    p.add_argument("--cohort", choices=COHORTS, action="append")
    p.add_argument("--out", type=Path, default=HOME/"tables")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    write(outputs(a.source, a.cohort or COHORTS), a.out, a.check)
