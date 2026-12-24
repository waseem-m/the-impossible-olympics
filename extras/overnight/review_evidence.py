"""Audit archived confirmation pairs and hurdle reset prefixes without fitting policies."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from overnight.finalists import interval
from tier1.common import read, save, sha, write_csv

CANDIDATE = "193202-direct"
SPEED_REFERENCES = ("length/usual0/4096", "memory.progressive.4114@384")


def earth_pairs(candidate, reference, keys):
    def index(rows):
        by_key = {}
        for row in rows:
            key = row["key"]
            if key in by_key or row["event"] != "earth":
                raise ValueError("Expected one Earth race per key")
            if row["survive"] not in (0, 1) or (row["survive"] and row["time"] != 20.):
                raise ValueError("Expected a binary 20-second finish")
            by_key[key] = row
        if not by_key or by_key.keys() != set(keys):
            raise ValueError("Race coverage differs from the registered panel")
        return by_key

    left, right = index(candidate), index(reference)
    pairs = [(left[k], right[k]) for k in sorted(left)]
    for a, b in pairs:
        if (a["start"], a["physics"], a["plan"]) != (b["start"], b["physics"], b["plan"]):
            raise ValueError(f"Start or physics mismatch for key {a['key']}")
    return pairs


def distance_summary(pairs):
    n = len(pairs)
    left, right = ([r["metres"] for r in group] for group in zip(*pairs))
    delta, low, high = interval(left, right)
    # Bootstrap the threshold contrast within pairs, including variation in the
    # reference mean. This is stronger than checking whether the CI excludes zero.
    _, margin_low, margin_high = interval(left, 1.03 * np.asarray(right))
    right_mean = fmean(right)
    row = dict(n=n, candidate_mean_m=fmean(left), reference_mean_m=right_mean,
               all_delta_m=delta, all_low_m=low, all_high_m=high, all_delta_pct=100*delta/right_mean,
               above_3pct_low_m=margin_low, above_3pct_high_m=margin_high)
    for label, outcomes in (("joint", (1, 1)), ("candidate_only", (1, 0)),
                            ("reference_only", (0, 1)), ("neither", (0, 0))):
        subgroup = [(a["metres"], b["metres"]) for a, b in pairs
                    if (a["survive"], b["survive"]) == outcomes]
        row[label+"_n"] = len(subgroup)
        row[label+"_contribution_m"] = sum(a-b for a, b in subgroup)/n
        if label == "joint":
            x, y = zip(*subgroup) if subgroup else ((), ())
            d, lo, hi = interval(x, y) if subgroup else (None, None, None)
            row.update(joint_candidate_m=fmean(x) if x else None, joint_reference_m=fmean(y) if y else None,
                       joint_delta_m=d, joint_low_m=lo, joint_high_m=hi)
    return row


def confirmation(folder):
    reg = read(folder/"registration.json")
    groups = {g["item"]["name"]: g for g in read(folder/"independent.json") if g["item"]["category"] == "earth"}
    for item in reg["roster"]:
        if item["category"] == "earth" and groups[item["name"]]["item"] != item:
            raise ValueError(f"Checkpoint or roster mismatch for {item['name']}")
    candidate = groups[CANDIDATE]
    keys = reg["keys"]
    rows = []
    for name in SPEED_REFERENCES:
        ref = groups[name]
        pairs = earth_pairs(candidate["rows"], ref["rows"], keys)
        rows.append(dict(candidate=CANDIDATE, age=candidate["item"]["age"], reference=name,
                         **distance_summary(pairs), candidate_sha256=candidate["item"]["sha256"],
                         reference_sha256=ref["item"]["sha256"]))
    pace = [(r["reference"], r["all_delta_pct"], r["all_low_m"] > 0.) for r in rows]
    leap = groups["Leap"]
    stable = earth_pairs(candidate["rows"], leap["rows"], keys)
    finishes, leap_finishes = zip(*[(a["survive"], b["survive"]) for a, b in stable])
    delta, low, high = interval(finishes, leap_finishes)
    return rows, dict(registered_rule=reg["fastest_runner_rule"], candidate=CANDIDATE, n=len(keys),
                      finishes=sum(finishes), finish_pct=100*fmean(finishes), leap_finishes=sum(leap_finishes),
                      finish_difference_pp=100*delta, finish_difference_ci_pp=[100*low, 100*high],
                      observed_95pct_finishes=fmean(finishes)>=.95, observed_within_3pp_of_leap=delta>=-.03,
                      speed=[dict(reference=n, gain_pct=g, observed_above_3pct=g>3.,
                                  paired_distance_interval_above_zero=positive) for n, g, positive in pace])


def landing_phase(cross, gap, feet):
    """Locate the first touchdown after the flight through the first hurdle centre."""
    from measure import interval as span_at

    flight = span_at(gap >= .015, cross)
    if flight is None:
        return "unclassified_flight"
    after = feet[flight[1]+1:].any(axis=1).nonzero()[0]
    if not len(after):
        return "pre_touchdown"
    touchdown = flight[1]+1+int(after[0])
    return "post_touchdown_200ms_elapsed" if len(gap)-1 >= touchdown+100 else "post_touchdown_under_200ms"


def landing_banks(base):
    # Replay only the saved commands up to the saved snapshot. No learner or donor inference.
    import torch
    from academy.exam import geometry
    from approach_states import state
    from athlete_audit.benchmark import geometry_hash
    from overnight.hurdle_access import replay
    from tier1.obstacles import Track, ordinary

    original = base/"overnight-hurdle-access-v4"
    source = base/"overnight-self-starts"
    cfg = read(original/"registration.json")["jobs"][0]["parent"]["recipe"]
    original_sha = read(original/"bank.json")["sha256"]
    matched_sha = read(source/"bank.json")["checkpoint"]
    for path, digest in ((original/"bank.pt", original_sha), (source/"banks.pt", matched_sha)):
        if sha(path) != digest:
            raise ValueError(f"Bank hash mismatch for {path.name}")
    initial = torch.load(original/"bank.pt", weights_only=False)
    matched = torch.load(source/"banks.pt", weights_only=False)
    rows = []
    for label, bank, digest in (("access_v4", initial, original_sha),
                                ("self_starts_self", matched["self"], matched_sha),
                                ("self_starts_borrowed", matched["borrowed"], matched_sha)):
        counts = Counter()
        for item in bank["landing"]:
            track = Track("biped", cfg)
            key, panel = item["key"], item["panel"]
            plan = ordinary("biped", key, panel)
            track.begin(key, plan)
            assert geometry_hash(track.e) == item["physics"] and track.initial == item["start"]
            replay(track, key, panel, item["commands"])
            np.testing.assert_array_equal(state(track.e), item["state"])
            assert track.e.t == item["clock"] and track.sensor.next == item["next_gate"] == 1
            poses = track.e.trace[:track.e.t*4+1]
            _, gap, feet, edge = geometry(poses)
            assert np.any(edge > plan[0][0]+.055)
            cross = np.flatnonzero(poses[:, 0] >= plan[0][0])
            counts[landing_phase(int(cross[0]) if len(cross) else -1, gap, feet)] += 1
            if hasattr(track.e, "close"):
                track.e.close()
        rows.append(dict(bank=label, total=len(bank["landing"]), **{label: counts[label] for label in
                         ("pre_touchdown", "post_touchdown_under_200ms", "post_touchdown_200ms_elapsed",
                          "unclassified_flight")}, sha256=digest))
    return rows


def main(base, out):
    confirm = base/"overnight-confirm"
    races, criteria = confirmation(confirm)
    stages = landing_banks(base)
    out.mkdir(parents=True)
    write_csv(out/"confirm-paired-distance.csv", races)
    write_csv(out/"hurdle-landing-phases.csv", stages)
    save(out/"confirm-promotion-audit.json", dict(**criteria,
         confirmation_sha256=sha(confirm/"independent.json"),
         registration_sha256=sha(confirm/"registration.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.archive, args.output)
