"""Chronological throughput replay and scoring of actually issued forecasts.

Inputs are ordered by time. Rates are decisions per wall second, absolute
timestamps are Unix seconds, and all percentage errors use the observed value
as denominator. No stage ETA is reconstructed from historical throughput.
"""

from bisect import bisect_left, bisect_right
from datetime import datetime
from operator import itemgetter
from statistics import fmean, median


_AT = itemgetter("at")
_METHODS = ("previous", "legacy", "smoothed", "workload")
_TRAINING = ("prior", "fit", "tier", "access")
_TOLERANCE = 180  # about one production snapshot


def _nearest(rows, at, end=None):
    """Nearest observation in rows[:end], without copying the prefix."""
    end = len(rows) if end is None else end
    i = bisect_left(rows, at, hi=end, key=_AT)
    candidates = range(max(0, i - 1), min(i + 1, end))
    index = min(candidates, key=lambda j: abs(rows[j]["at"] - at))
    return index if abs(rows[index]["at"] - at) <= _TOLERANCE else None


def _rate(a, b):
    if b["decisions"] >= a["decisions"] and b["at"] > a["at"]:
        return (b["decisions"] - a["decisions"]) / (b["at"] - a["at"])


def _legacy(row):
    grant = row.get("grant", {}).get("corrected")
    rates = row.get("training_rates", ())
    if grant is not None and len(rates) > 1 and rates[1] is not None:
        return rates[1] * grant


def _workload(hour, half, now):
    # One-hour productivity per training worker × recent effective workers.
    # Idle time and non-training work both reduce available training capacity.
    if any(not r.get("worker_seconds") for r in (hour, half, now)):
        return None

    def training(row):
        return sum(row["worker_seconds"].get(kind, 0) for kind in _TRAINING)

    seconds = training(now) - training(hour)
    recent = training(now) - training(half)
    busy = sum(now["worker_seconds"].values()) - sum(half["worker_seconds"].values())
    grant = now.get("grant", {}).get("corrected")
    if grant is None or seconds <= 0 or not 0 <= recent <= busy + 1e-6:
        return None
    workers = min(grant, busy / (now["at"] - half["at"]))
    share = recent / busy if busy > 0 else 0
    return (now["decisions"] - hour["decisions"]) / seconds * workers * share


def _estimates(rows, i):
    now = rows[i]
    estimates = dict.fromkeys(_METHODS)
    estimates["legacy"] = _legacy(now)
    half = _nearest(rows, now["at"] - 1800, i + 1)
    hour = _nearest(rows, now["at"] - 3600, i + 1)
    if half is not None:
        estimates["previous"] = _rate(rows[half], now)
    if hour is not None:
        estimates["smoothed"] = _rate(rows[hour], now)
        if half is not None and estimates["smoothed"] is not None:
            estimates["workload"] = _workload(rows[hour], rows[half], now)
    return estimates


def predict(rows, method):
    """Next half-hour decisions/s at the last snapshot, or None if unknown."""
    return _estimates(rows, len(rows) - 1).get(method) if rows else None


def _metrics(pairs):
    errors = [predicted - actual for predicted, actual in pairs]
    percentages = [100 * abs(p - a) / a for p, a in pairs if a > 0]
    # Retain stalls in MAE. Percentage errors are undefined for zero progress.
    return {
        "n": len(errors),
        "n_pct": len(percentages),
        "mae": fmean(map(abs, errors)) if errors else None,
        "mape": fmean(percentages) if percentages else None,
        "median_ape": median(percentages) if percentages else None,
        "optimistic": sum(e > 0 for e in errors),
    }


def _replay(rows, split):
    samples = {m: {"train": [], "holdout": []} for m in (30, 60, 120)}
    train_end = bisect_right(rows, split, key=_AT) if rows else 0
    for i, row in enumerate(rows):
        estimates = _estimates(rows, i)
        train = row["at"] < split
        cutoff = split if train else rows[-1]["at"]
        for minutes, parts in samples.items():
            target = row["at"] + minutes * 60
            if target > cutoff:
                break
            j = _nearest(rows, target, train_end if train else len(rows))
            if j is None:
                continue
            actual = _rate(row, rows[j])
            if actual is None:
                continue
            parts["train" if train else "holdout"].append((estimates, actual))

    # Compare methods on identical origins, even when worker counters are
    # absent. A method with fewer available forecasts cannot win by abstaining.
    results = {}
    for minutes, parts in samples.items():
        results[str(minutes)] = {}
        for part, observations in parts.items():
            available = {k: sum(e[k] is not None for e, _ in observations) for k in _METHODS}
            eligible = [k for k in _METHODS if available[k] >= 0.8 * len(observations)]
            common = [(e, a) for e, a in observations if all(e[k] is not None for k in eligible)]
            results[str(minutes)][part] = {
                k: _metrics([(e[k], a) for e, a in common] if k in eligible else [])
                for k in _METHODS
            }
    return results


def _audit(rows):
    """Fixed December 28 replay, including its original ten-snapshot stride."""
    if not rows:
        return {}

    def find(hm):
        return _nearest(rows, datetime.fromisoformat(f"2026-12-28T{hm}:00+02:00").timestamp())

    audit = {}
    start, end = find("11:26"), find("17:31")
    if start is not None and end == start + 120:
        points = rows[start:end + 1:10]
        actual = [_rate(a, b) for a, b in zip(points, points[1:])]
        legacy = [_legacy(r) for r in points[:-1]]
        if None not in actual and None not in legacy:
            audit.update(
                start=points[0]["at"], end=points[-1]["at"],
                legacy=_metrics(list(zip(legacy, actual))),
                # First window seeds the predictor for the eleven following it.
                previous=_metrics(list(zip(actual, actual[1:]))),
            )
    start, end = find("16:01"), find("17:37")
    if start is not None and end is not None:
        a, b = rows[start], rows[end]
        speed = _legacy(a)
        first, last = (r.get("expected", {}).get("all") for r in (a, b))
        if speed and first and last and _rate(a, b) is not None:
            delta = (last - first) / 60
            progress = (b["at"] - a["at"] - (b["decisions"] - a["decisions"]) / speed) / 60
            audit["drift"] = {
                "start": a["at"], "end": b["at"], "delta_minutes": delta,
                "progress_minutes": progress, "repricing_minutes": delta - progress,
            }
    return audit


def _prospective(rows, history):
    """Score only forecasts saved before the observation. Never rerun today's
    model on historical inputs or confuse a legacy finish date with a rate.
    """
    names = ('issued', 'graph', 'short', 'legacy')
    pairs = {k: [] for k in names}
    matched = {k: [] for k in names}
    revisions = {}
    totals = {r["asof"]: r["decisions"] for r in history}
    totals.update((r["at"], r["decisions"]) for r in rows)
    actuals = [{"at": t, "decisions": totals[t]} for t in sorted(totals)]
    baseline = {r["at"]: _legacy(r) for r in rows}
    for row in history:
        origin = row["asof"]
        target = origin + 1800
        if target > actuals[-1]["at"] or not 0 <= row["at"] - origin <= _TOLERANCE:
            continue
        j = _nearest(actuals, target)
        if j is None:
            continue
        observed = _rate({"at": origin, "decisions": row["decisions"]}, actuals[j])
        if observed is None:
            continue
        # v1 retained graph and combined estimates. A legacy forecast is
        # recoverable only from that exact archived production snapshot.
        forecasts = dict(issued=row.get("prediction"), graph=row.get("graph_30m"),
                         short=row.get("short_30m"),
                         legacy=row.get("legacy_30m", baseline.get(origin)))
        version = row.get("decision_model", "eta-v1")
        if version not in revisions:
            revisions[version] = {k: [] for k in names}
        for name, prediction in forecasts.items():
            if prediction is not None:
                pair = (prediction, observed)
                pairs[name].append(pair)
                revisions[version][name].append(pair)
                if None not in forecasts.values():
                    matched[name].append(pair)

    def scores(data):
        return {name: _metrics(items) for name, items in data.items()}

    return scores(pairs), scores(matched), {v: scores(values) for v, values in revisions.items()}


def _milestones(history):
    """Use first observed completion as the endpoint, with polling uncertainty."""
    stages = {}
    for row in history:
        for stage in row.get("stages", ()):
            stages.setdefault(stage["name"], []).append((row, stage))
    result = {}
    for name, records in stages.items():
        actual = next((s.get("actual") or r["asof"] for r, s in records if s["state"] == "complete"), None)
        errors, legacy, covered = [], [], []
        for row, stage in records:
            if actual is None or row["at"] >= actual or row["asof"] >= actual:
                continue
            if stage.get("eta") is not None:
                errors.append((stage["eta"] - actual) / 60)
            if stage.get("low") is not None and stage.get("high") is not None:
                covered.append(stage["low"] <= actual <= stage["high"])
            if name == "Mandatory package" and row.get("legacy") is not None:
                legacy.append(abs(row["legacy"] - actual) / 60)
        result[name] = {
            "first_complete": actual, "n": len(errors),
            "mae_minutes": fmean(map(abs, errors)) if errors else None,
            "bias_minutes": fmean(errors) if errors else None,
            "range_n": len(covered), "covered": sum(covered),
            "coverage_pct": 100 * fmean(covered) if covered else None,
            "legacy_n": len(legacy), "legacy_mae_minutes": fmean(legacy) if legacy else None,
        }
    return result


def backtest(rows, history):
    """Select by training median APE. Hold out the last third of elapsed time.

    Rolling samples overlap. Each method must cover 80% of the origins in its
    split to enter that comparison. Rank on shared origins with at least three
    nonzero outcomes, breaking ties by MAE. Default to the trailing 30 minutes.
    """
    split = rows[0]["at"] + (rows[-1]["at"] - rows[0]["at"]) * 2 / 3 if rows else None
    horizons = _replay(rows, split)
    train = horizons["30"]["train"]
    valid = [k for k in _METHODS if train[k]["n_pct"] >= 3]
    chosen = min(valid, key=lambda k: (train[k]["median_ape"], train[k]["mae"])) if valid else "previous"
    by_model, matched, revisions = _prospective(rows, history)
    return {
        "chosen": chosen, "split": split, "metrics": horizons["30"]["holdout"],
        "horizons": horizons, "audit": _audit(rows),
        "prospective": by_model["issued"], "prospective_by_model": by_model,
        "prospective_matched": matched, "prospective_by_revision": revisions,
        "milestones": _milestones(history),
    }
