"""Chronological throughput replay and scoring of actually issued forecasts.

Inputs are ordered by time. Rates are decisions per wall second, absolute
timestamps are Unix seconds, and all percentage errors use the observed value
as denominator. No stage ETA is reconstructed from historical throughput.
"""

from bisect import bisect_left, bisect_right
from datetime import datetime
from operator import itemgetter
from statistics import fmean, median

from .capacity import legacy_private, private_completion, windows, comparable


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


def _training_end(rows, history, now=float("inf")):
    """First observed completion of the registered budget, never an idle plateau.

    Some older snapshots lack a total. Only fill that gap when the observed
    registration is unambiguous. An issued forecast carries its source time.
    """
    points = [(r["at"], r) for r in rows if r["at"] <= now]
    for r in history:
        issued = r.get("issued_at", r["at"])
        at = r.get("asof", r["at"])
        if at <= issued <= now and "decisions" in r:
            points.append((at, r))
    budgets = {r["total"] for _, r in points if r.get("total") is not None}
    budget = next(iter(budgets)) if len(budgets) == 1 else None
    return min((at for at, r in points if r["decisions"] == r.get("total", budget)),
               default=float("inf"))


def _replay(rows, split, training_end):
    samples = {m: {"train": [], "holdout": []} for m in (30, 60, 120)}
    train_end = bisect_right(rows, split, key=_AT) if rows else 0
    for i, row in enumerate(rows):
        # Later observations can close an earlier horizon, never originate one.
        if row["at"] >= training_end:
            break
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
            if training_end <= target:
                # The terminal count is constant after completion. Include the
                # idle suffix of the full horizon even with irregular polling.
                terminal = rows[bisect_left(rows, training_end, key=_AT)]
                actual = (terminal["decisions"] - row["decisions"]) / (minutes * 60)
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


def _issued_rate(actuals, row, horizon):
    """Score the exact issued window only after both boundaries are observed.

    Interpolate cumulative decisions for scoring only, within a normal status
    interval. Older versions without an issue stamp retain their old scoring.
    """
    start=row.get("issued_at")
    if start is None:
        start=row["asof"]
        if not 0<=row["at"]-start<=_TOLERANCE or start+horizon>actuals[-1]["at"]:
            return None
        j=_nearest(actuals,start+horizon)
        if j is not None:
            return _rate({"at":start,"decisions":row["decisions"]},actuals[j])
        return None
    if not row["at"]<=start or not 0<=start-row["asof"]<=_TOLERANCE:
        return None

    def cumulative(t):
        i=bisect_left(actuals,t,key=_AT)
        if i==len(actuals):
            return None
        b=actuals[i]
        if b["at"]==t:
            return b["decisions"]
        if not i:
            return None
        a=actuals[i-1]
        if b["at"]-a["at"]>2*_TOLERANCE or b["decisions"]<a["decisions"]:
            return None
        return a["decisions"]+(t-a["at"])*_rate(a,b)

    lower,upper=cumulative(start),cumulative(start+horizon)
    if lower is not None and upper is not None and upper>=lower:
        return (upper-lower)/horizon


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
    training_end = _training_end(rows, history)
    for row in history:
        origin = row["asof"]
        if row.get("issued_at", row["at"]) >= training_end or row["decisions"] == row.get("total"):
            continue
        observed = _issued_rate(actuals,row,1800)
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


def _observed_stages(row):
    # A historical issue may contain a positive dispatcher observation and
    # a stale page. Keep the archived row intact. Score against the first
    # positive signal, without rewarding a forecast made after completion.
    signal=legacy_private(row)
    for stage in row.get("stages",()):
        if signal and stage["name"]=="Panel scoring":
            yield dict(stage,state="complete",actual=signal)
        else:
            yield stage


def _model(row):
    return row.get("model_version",row.get("decision_model","eta-v1"))


def eligible(row, stage, actual):
    """One rule for pooled, per-version, matched legacy and range scores."""
    issued=row.get("issued_at",row["at"])
    return (stage["state"] in ("projected","conditional","running")
            and stage.get("feasibility") not in ("infeasible","blocked","disputed")
            and stage.get("eta") is not None and row["at"]<=issued
            and row.get("asof",row["at"])<=issued
            and (actual is None or issued<actual))


def _milestones(history, version=None):
    """Score only published, operationally possible predictions with a common truth."""
    stages={}
    result={}
    for row in history:
        for stage in _observed_stages(row):
            stages.setdefault(stage["name"],[]).append((row,stage))
    for name,records in stages.items():
        actual=None
        basis="observed by"
        disputed=False
        scopes=set()
        for row,stage in records:
            issued=row.get("issued_at",row["at"])
            if not row["at"]<=issued or row.get("asof",row["at"])>issued:
                continue
            if name in ("Diagnostic scoring","Endpoint diagnostic"):
                scope=row.get("telemetry",{}).get("scope")
                if scope:
                    scopes.add(scope)
            if stage["state"]=="disputed":
                disputed=True
            if stage["state"]!="complete":
                continue
            t=stage.get("actual") or row.get("asof")
            if t is None or t>issued:
                continue
            # Prefer a corroborated ledger finish to a legacy file timestamp.
            explicit=stage.get("time_basis")=="recorded"
            if actual is None or (basis!="recorded" and explicit):
                actual=t
                basis=stage.get("time_basis","observed by")
            elif explicit and t!=actual:
                disputed=True
        if disputed or len(scopes)>1:
            disputed=True
            basis="disputed"
            actual=None
        errors,legacy,covered,central,matched=[],[],[],[],[]
        excluded=0
        for row,stage in records:
            if version is not None and _model(row)!=version:
                continue
            if not eligible(row,stage,actual) or disputed:
                if stage["state"]!="complete":
                    excluded+=1
                continue
            central.append(stage["eta"])
            if actual is None:
                continue
            errors.append((stage["eta"]-actual)/60)
            if stage.get("low") is not None and stage.get("high") is not None:
                covered.append(stage["low"]<=actual<=stage["high"])
            if name=="Mandatory package" and row.get("legacy") is not None:
                legacy.append(abs(row["legacy"]-actual)/60)
                matched.append(abs(errors[-1]))
        shifts=[abs(b-a)/60 for a,b in zip(central,central[1:])]
        result[name]=dict(first_complete=actual,basis=basis,disputed=disputed,
            n=len(errors),excluded=excluded,
            mae_minutes=fmean(map(abs,errors)) if errors else None,
            bias_minutes=fmean(errors) if errors else None,
            volatility_minutes=fmean(shifts) if shifts else None,
            range_n=len(covered),covered=sum(covered),
            coverage_pct=100*fmean(covered) if covered else None,
            legacy_n=len(legacy),legacy_mae_minutes=fmean(legacy) if legacy else None,
            matched_mae_minutes=fmean(matched) if matched else None)
    return result


def backtest(rows, history):
    """Select by training median APE. Hold out the last third of elapsed time.

    Rolling samples overlap. Each method must cover 80% of the origins in its
    split to enter that comparison. Rank on shared origins with at least three
    nonzero outcomes, breaking ties by MAE. Default to the trailing 30 minutes.
    """
    training_end = _training_end(rows, history)
    if rows:
        start = rows[0]["at"]
        split = start + max(0, min(training_end, rows[-1]["at"]) - start) * 2 / 3
    else:
        split = None
    horizons = _replay(rows, split, training_end)
    train = horizons["30"]["train"]
    valid = [k for k in _METHODS if train[k]["n_pct"] >= 3]
    chosen = min(valid, key=lambda k: (train[k]["median_ape"], train[k]["mae"])) if valid else "previous"
    by_model, matched, revisions = _prospective(rows, history)
    return {
        "scoring_policy":"issued-v3.2", "chosen": chosen, "split": split, "metrics": horizons["30"]["holdout"],
        "training_complete_at": None if training_end == float("inf") else training_end,
        "horizons": horizons, "audit": _audit(rows),
        "prospective": by_model["issued"], "prospective_by_model": by_model,
        "prospective_matched": matched, "prospective_by_revision": revisions,
        "milestones": _milestones(history),
    }


# Additional scores for the concurrent observer. Forecasts are the only origins.
# Measurements collected afterwards are used solely to evaluate those forecasts.
_HORIZONS = (15, 30, 60)
_TOTALS = {"panel": 36_288, "diagnostic": 8_448}


def _windows(samples,key):
    return [(a,b,n) for a,b,n,_ in windows(samples,key,float("inf"))]


def _counts(windows, target, key, private_by=None):
    """Bound the cumulative count using observations on both sides of a target.

    Use the midpoint of each source window to estimate the trajectory between
    them. The two observed counts remain the error envelope. Do not extrapolate
    across missed refreshes or treat a repeated publication as a new count.
    """
    # A positive empty-queue observation bounds completion from above.
    # Do not insert it into the interpolation windows for earlier targets.
    if key=='panel' and private_by is not None and target>=private_by:
        return (_TOTALS[key],)*3
    i = bisect_right(windows, target, key=itemgetter(1)) - 1
    j = bisect_left(windows, target, key=itemgetter(0))
    if i < 0:
        return
    a, b, low = windows[i]
    if low == _TOTALS[key] or a == b == target:
        return low, low, low
    if j >= len(windows):
        return
    c, d, high = windows[j]
    if c - b > (1_200 if key == "panel" else 180) or high < low:
        return
    x, y = (a + b) / 2, (c + d) / 2
    if x < y:
        return low + (high - low) * (target - x) / (y - x), low, high


def _workers(samples, start, end):
    """Estimated average occupancy with sensitivity to between-sample changes.

    Clip the trapezoids to the forecast period. Endpoint extrema describe
    sensitivity, not guaranteed bounds on unknown changes between observations.
    """
    i = bisect_right(samples, start, key=_AT) - 1
    j = bisect_left(samples, end, key=_AT)
    if i < 0 or j >= len(samples):
        return
    total = low = high = 0.
    for k in range(i, j):
        a, b = samples[k], samples[k+1]
        x, y = a.get("workers"), b.get("workers")
        dt = b["at"] - a["at"]
        if (type(x) is not int or type(y) is not int or not 0 <= min(x, y) <= max(x, y) <= 21
                or not 0 < dt <= 100 or a.get("epoch") != b.get("epoch")
                or a.get("scope")!=b.get("scope") or a.get("issue") or b.get("issue")):
            return
        left, right = max(start, a["at"]), min(end, b["at"])
        weight = (right - left) / (end - start)
        total += weight * (x + (y-x) * ((left + right)/2 - a["at"]) / dt)
        low += weight * min(x, y)
        high += weight * max(x, y)
    return total, low, high


def _interval_metrics(points):
    """Each tuple contains forecast, centre estimate and observed interval."""
    errors = [p-v for p, v, lo, hi in points]
    return dict(n=len(points), n_interval=sum(lo != hi for _, _, lo, hi in points),
                mae=fmean(map(abs, errors)) if points else None,
                bias=fmean(errors) if points else None,
                mae_low=fmean(max(0, lo-p, p-hi) for p, _, lo, hi in points) if points else None,
                mae_high=fmean(max(abs(lo-p), abs(p-hi)) for p, _, lo, hi in points) if points else None)


def concurrent(history, samples, now, rows=()):
    """Additive, revision-specific prospective metrics. Never refit old issues.

    Anchor all horizons at publication. Status timestamps locate source
    observations and serve as a freshness check.
    """
    samples = sorted((s for s in samples if s["at"] <= now), key=_AT)
    panel_windows=_windows(samples,"panel")
    identities={(s.get("scope"),s.get("registration")) for s in samples
                if s.get("scope") and s.get("registration") and not s.get("issue")}
    diag_windows={}
    available=[r for r in history if r["at"]<=r.get('issued_at',r["at"])<=now]
    disputed=any(st['state']=='disputed' and st['name'] in ('Endpoint diagnostic','Diagnostic scoring')
                 for r in available for st in r.get('stages',[]))
    private_by=private_completion(samples,history,now)
    training_end = _training_end(rows, history, now)
    totals = {r["at"]: r["decisions"] for r in rows if r["at"] <= now}
    versions = {}
    for row in history:
        origin = row["at"]
        issued = row.get("issued_at", origin)
        if not origin <= issued <= now:
            continue
        version = row.get("model_version", row.get("decision_model", "eta-v1"))
        asof = row.get("asof", origin)
        if asof > issued:
            continue
        if "decisions" in row:
            totals.setdefault(asof, row["decisions"])
        versions.setdefault(version, []).append((row, dict(at=issued, asof=asof)))
    actuals = [{"at": t, "decisions": totals[t]} for t in sorted(totals)]
    scores = {}
    for version, items in versions.items():
        by_key = {k: {str(m): [] for m in _HORIZONS} for k in (*_TOTALS, "workers")}
        training = []
        for row, record in items:
            origin, issued, asof = row["at"], record["at"], record["asof"]
            pred = row.get("training_15m")
            if (pred is not None and "decisions" in row and actuals and issued+900<=now
                    and issued < training_end and row["decisions"] != row.get("total")):
                rate=_issued_rate(actuals,row,900)
                if rate is not None:
                    training.append((pred,rate,rate,rate))
            for key, horizons in by_key.items():
                # Do not reward repeatedly forecasting an already completed panel.
                telem = row.get("telemetry", {})
                if ((key == "panel" and (telem.get("panel") == _TOTALS[key] or telem.get("private_scored_at") or legacy_private(row)))
                        or (key in ("diagnostic", "workers") and telem.get("diagnostic_batches") == 528)):
                    continue
                if key=="diagnostic" and disputed:
                    continue
                observed=panel_windows
                if key=="diagnostic":
                    identity=(telem.get('scope'),telem.get('registration'))
                    # A forecast before drainage can only be evaluated when the
                    # subsequent handoff is unique, never against an arbitrary run.
                    if None in identity and identities:
                        matches=[pair for pair in identities if all(x is None or x==y
                                 for x,y in zip(identity,pair))]
                        if len(matches)!=1:
                            continue
                        identity=matches[0]
                    if identity not in diag_windows:
                        diag_windows[identity]=_windows(comparable(samples,key,*identity),key)
                    observed=diag_windows[identity]
                predictions = row.get("projected", {}).get(key, {})
                for minutes, points in horizons.items():
                    target = issued + int(minutes)*60
                    p = predictions.get(minutes)
                    if p is None or not issued < target <= now:
                        continue
                    obs = (_workers(samples, issued, target) if key == "workers"
                           else _counts(observed, target, key, private_by))
                    if obs is not None:
                        points.append((p, *obs))
        scores[version] = {k: {m: _interval_metrics(v) for m, v in horizons.items()}
                           for k, horizons in by_key.items()}
        scores[version]["training"] = {"15": _interval_metrics(training)}
        scores[version]["milestones"] = _milestones(available,version)
    return scores
