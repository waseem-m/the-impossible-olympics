"""Export the pilot with classifications recomputed from preserved substep signals."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

from athlete_audit.benchmark import read
from athlete_audit.cat_falls import summarize


def trials(pilot):
    for f in sorted(pilot.glob("[0-9]*.json")):
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as signal:
            for row in read(f):
                x = signal[str(row["key"])]
                score = summarize(x, .01, float(x[0,0]))
                assert score["primary"] == row["fall_aware"]["primary"]
                assert score["sensitivity"] == row["fall_aware"]["sensitivity"]
                if row["sport"]=="hurdles":
                    score["legal_and_no_support_fall"] = int(row["original"]["legal"] and
                                                              score["primary"]["onset_s"] is None)
                yield {**row,"fall_aware":score}


def report(pilot, target):
    grouped=defaultdict(list)
    for row in trials(pilot):
        grouped[row["id"],row["name"],row["sport"],row["event"]].append(row)
        if row["sport"]=="running":
            grouped[row["id"],row["name"],row["sport"],"six-event mean"].append(row)
    with target.open("x",newline="") as f:
        out=csv.writer(f)
        out.writerow(["id","checkpoint","sport","event","n","original_m","fall_aware_m","falls",
                      "original_legal","legal_with_support_check","mean_clean_jumps",
                      "mean_upright_foot_s","mean_other_limb_s","mean_flight_s","mean_trunk_support_s",
                      "mean_light_trunk_s","mean_inverted_air_s","mean_inverted_support_s",
                      "mean_inverted_support_m","sensitivity_falls_50ms","sensitivity_falls_200ms",
                      "sensitivity_falls_5pct","sensitivity_falls_20pct"])
        for group,rows in sorted(grouped.items()):
            scores=[a["fall_aware"] for a in rows]
            sport=group[2]
            out.writerow([*group,len(rows), fmean(a["original"]["metres"] for a in rows),
                          fmean(s["primary"]["metres"] for s in scores),
                          sum(s["primary"]["onset_s"] is not None for s in scores),
                          sum(a["original"]["legal"] for a in rows) if sport=="hurdles" else "",
                          sum(s["legal_and_no_support_fall"] for s in scores) if sport=="hurdles" else "",
                          fmean(s["jumps"] for s in scores),
                          *(fmean(s["seconds_by_state"][key] for s in scores)
                            for key in ("foot_supported","other_limb_support","flight","trunk_support",
                                        "light_trunk_contact")),
                          fmean(s["inverted_air_s"] for s in scores),
                          fmean(s["seconds_by_state"]["inverted_support"] for s in scores),
                          fmean(s["inverted_supported_m"] for s in scores),
                          *(sum(s["sensitivity"][k]["onset_s"] is not None for s in scores)
                            for k in ("0.10/0.05","0.10/0.20","0.05/0.10","0.20/0.10"))])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("target",type=Path)
    opts=p.parse_args()
    report(opts.pilot,opts.target)
