"""Offline, deterministic views of saved ETA observations."""

from datetime import datetime
from html import escape
import re
from zoneinfo import ZoneInfo


ISRAEL = ZoneInfo("Asia/Jerusalem")
UNKNOWN = "Unavailable"
CAUTION = "Check for a newer snapshot if this one is over 10 minutes old."
RANGE_NOTE = "Ranges are empirical and uncalibrated. They carry no guaranteed coverage."


def _date(at, year=False):
    if at is None:
        return UNKNOWN
    return datetime.fromtimestamp(at, ISRAEL).strftime("%d %b %Y %H:%M" if year else "%d %b %H:%M")


def _duration(seconds):
    if abs(seconds) < 60:
        return f"{abs(seconds):.0f} s"
    hours, minutes = divmod(round(abs(seconds) / 60), 60)
    return f"{hours} h {minutes:02} min" if hours else f"{minutes} min"


def _change(seconds):
    if not seconds:
        return "No change"
    return _duration(seconds) + (" later" if seconds > 0 else " earlier")


def _margin(deadline, eta):
    if eta is None:
        return UNKNOWN
    if deadline == eta:
        return "On deadline"
    return _duration(deadline - eta) + (" spare" if deadline > eta else " late")


def _number(value, unit=""):
    return UNKNOWN if value is None else f"{value:,.2f}{unit}"


def _overview(row):
    main = row["stages"][0]
    eta = main["eta"]
    status = main["state"]
    if eta is not None and eta > row["at"]:
        status += " · " + _duration(eta - row["at"]) + " remaining"
    saved = f'Snapshot {_date(row["at"], True)} · Data through {_date(row["asof"], True)} · Israel time'
    if row.get('issue_id'):
        saved+=f" · Issue {row['issue_id']} · Last success {_date(row.get('issued_at'))}"
    done, total = row["decisions"], row["total"]
    progress = f"{done:,} / {total:,} mandatory motor decisions"
    if total:
        progress += " (over 99.9%, still training)" if .999<done/total<1 else f" ({done / total:.1%})"
    grant = row["grant"]
    slots = (f'Of 21 slots · {grant["corrected"]} corrected · {grant["visual"]} visual · '
             f'{grant["generic"]} generic · Critic III requested {grant["critic_requested"]}')
    if grant.get('supplementary'):
        slots += f' · {grant["supplementary"]} supplementary'
    return saved, status, progress, slots


def _deadlines(row):
    stages = {s["name"]: s for s in row["stages"]}
    for target in row["deadlines"]:
        stage = stages.get(target["stage"], {})
        eta, high, at = stage.get("eta"), stage.get("high"), target["at"]
        if eta is None:
            risk = stage.get("state") or "No forecast"
        elif stage.get("feasibility") == "infeasible":
            yield (target["label"], target["stage"], _date(at), "Hypothetical", "Hypothetical", "Infeasible")
            continue
        elif eta > at:
            risk = "Miss"
        elif high is None or stage.get('feasibility')=='unknown':
            risk = "No range"
        elif high > at or stage.get("feasibility") == "at risk":
            risk = "At risk"
        else:
            risk = "Within deadline"
        yield (target["label"], target["stage"], _date(at), _margin(at, eta), _margin(at, high), risk)


def _tables(row, accuracy):
    """Share units, comparisons and missing-value handling across both formats."""
    stages = row["stages"]
    yield "Stage timeline", ("Stage", "State", "Finish", "Empirical range", "Notes"), [
        (s["name"], s["state"], _date(s["eta"]),
         f'{_date(s["low"])} – {_date(s["high"])}' if s["low"] or s["high"] else UNKNOWN,
         s["note"]+(' · Previously accepted '+_date(s['historical_at']) if s.get('historical_at') else '')) for s in stages]
    yield "Deadline margins", ("Deadline", "Stage", "Target", "At estimate", "At late bound", "Risk"), list(_deadlines(row))
    if row.get("release"):
        gate=row["release"]
        yield "Local release authorization", ("State","Projected check","Normal cycle","Evidence"), [
            (gate["state"],_date(gate["eta"]) if gate["state"] in ("conditional","pending") else "—",
             _duration(gate["cycle"]),gate["note"])]
    current = stages[0]["eta"]
    yield "Mandatory finish by route", ("Route", "Finish", "Vs current"), [
        (route, _date(eta), UNKNOWN if None in (current, eta) else _change(eta - current))
        for route, eta in row["scenarios"].items()]
    yield "Why the ETA moved", ("Factor", "Change"), [
        (factor, _change(seconds)) for factor, seconds in row["attribution"].items()]
    revision=row.get("timing_revision")
    if revision:
        title=f"Verification model change · {_date(revision['before'])} to {_date(revision['after'])}"
        yield title, ("Historical factor","Change in minutes"), [
            (name,f"{seconds/60:+.2f}") for name,seconds in
            [*revision['changes'].items(),('Net ETA shift',revision['net'])]]
    yield "Mandatory work remaining", ("Source", "Worker-hours"), [
        (source, _number(hours)) for source, hours in row["costs"].items()]
    yield "Observed throughput", ("Lookback", "Aggregate decisions/s"), [
        (f"{minutes} min",_number(value)) for minutes,value in row.get("throughput",{}).items()]
    if row.get('input_times'):
        issued=row.get('issued_at',row['at'])
        yield 'Observation freshness', ('Signal','Source time','Age at issue'), [
            (key,_date(t),_duration(issued-t) if t and t<=issued else UNKNOWN)
            for key,t in row['input_times'].items()]
    if row.get('package_cost'):
        pc=row['package_cost']
        yield 'Package verification', ('Before receipt','All attempts','Interpretation'), [
            (_number(pc['projected'],' s'),_number(pc['attempts'],' s'),'Includes interruptions and retries')]
    if row.get('barriers'):
        from .graph import residual
        def clock(v):
            basis=', '.join(f"{x['stage']} {x['seconds']:.0f}s" for x in v['observations'])
            if v.get('basis')=='workload proxy':
                basis=(f"Proxy · four summaries {_duration(v['summaries'])} + "
                       f"170 curve checks {_duration(v['curves'])} · no prior package")
            if v.get('retained'):
                basis+=' · retained observation'
            if v.get('age') is not None:
                basis+=' · '+_duration(v['age'])+' old'
            if v.get('fresh_attempt'):
                basis+=' · late case allows a restart'
            return (str(v['actors'])+' estimated',_duration(v['seconds']),
                    _duration(v['elapsed']),_duration(residual(v)),
                    basis or 'Cold start')
        yield "Serial checks", ("Task","Roster entries","Total","Elapsed","Remaining","Timing basis"), [
            (key,*clock(v)) for key,v in row['barriers'].items()]
    info=row.get('capacity',{})
    if info:
        yield "Independent scheduler reading", ("Signal","Observed"), [
            ("Observer issue",_date(row.get('issued_at'))),
            ("Lease heartbeat",_date(info.get('heartbeat'))),
            ("Sample",_date(info.get('sample_at'))),
            ("Allocation check",info.get('issue') or 'Matched grant and owner'),
            ("Occupied diagnostic slots" if info.get('phase')=='diagnostic' else "Occupied supplementary slots",
             _number(info.get('current'))),
            ("Diagnostic target at tick" if info.get('phase')=='diagnostic' else "Residual limit at tick",
             _number(info.get('residual'))),
            ("Private queue empty by",_date(info.get('private_seen_at'))),
            ("First full count seen on dashboard",_date(info.get('first_full_page_at'))),
            ("Dashboard progress window",f"{_date(info['start'])} – {_date(info.get('verified_at'))}"),
            ("Status file modification",_date(info.get('dashboard_file_at'))),
            ("Publication first observed",_date(info.get('first_observed_at'))),
            ("Dashboard races committed",_number(info.get('direct'))),
            ("Private races completed" if info.get("private_seen_at") else "Estimated races now · provisional",
             _number(info.get('estimated_count'))),
            ("Worker seconds since count midpoint", _number(info.get('since_count',{}).get('seconds'))),
            ("Sensitivity over sampled intervals", " – ".join(_number(info.get('since_count',{}).get(k))
                                                            for k in ('low','high'))),
            ("Time covered by worker samples", f"{info.get('since_count',{}).get('coverage',0):.0%}"),
            ("Load adjustment",', '.join(row['load_effects']) or 'Insufficient matched variation'),
            ("Next 15 min · training",_number(row.get('training_15m'),' decisions/s'))]
        yield "Estimated worker cost per 16 races", ("Work","Worker seconds","Sensitivity","Sample coverage","Batches"), [
            (phase.title(),_number(fit.get('unit')) if fit else 'Prior',
             f"{fit['low']:.1f} – {fit['high']:.1f}" if fit else UNKNOWN,
             f"{fit['coverage']:.0%}" if fit else UNKNOWN,str(fit.get('batches',0)))
            for phase in ('panel','diagnostic') for fit in [info.get(phase+'_fit',{})]]
        yield "Concurrent projections", ("Horizon","Panel races","Diagnostic races","Mean optional slots"), [
            (m+' min',*[_number(row['projected'].get(k,{}).get(m)) for k in ('panel','diagnostic','workers')])
            for m in ('15','30','60')]
        model=accuracy.get('concurrent',{}).get(row['model_version'],{})
        yield "Prospective errors by horizon", ("Measure","Horizon","Samples","MAE","Bias","MAE sensitivity"), [
            (k,m+' min',str(v['n']),_number(v['mae']),_number(v['bias']),
             f"{v['mae_low']:.2f} – {v['mae_high']:.2f}" if v['n'] else UNKNOWN)
            for k in ('training','workers','panel','diagnostic') for m,v in model.get(k,{}).items()]
    if accuracy.get('training_complete_at') and accuracy.get('split'):
        yield "Training accuracy window", ("Split frozen at","Training ended","Scoring policy"), [
             (_date(accuracy['split']),_date(accuracy['training_complete_at']),
              "Earlier forecasts mature over their full horizons")]
    trials = [("Holdout · " + name + (" (selected)" if name == accuracy.get("chosen") else ""), score)
              for name, score in accuracy.get("metrics", {}).items()]
    if "prospective" in accuracy:
        trials.append(("As issued", accuracy["prospective"]))
    models = {"graph":"Discrete-event simulator", "short":"Short-term predictor",
              "legacy":"Legacy estimator", "issued":"Combined"}
    for key, stats in accuracy.get("prospective_by_model", {}).items():
        if key != "issued":
            trials.append(("Prospective · " + models[key], stats))
    for key, stats in accuracy.get("prospective_matched", {}).items():
        if stats["n"]:
            trials.append(("Same origins · " + models[key], stats))
    yield "30 min throughput errors", ("Method", "Samples", "MAE (decisions/s)", "MAPE"), [
        (name, str(score["n"]), _number(score["mae"]), _number(score["mape"], "%"))
        for name, score in trials]
    if accuracy.get('scoring_policy'):
        yield "Milestones by observer version", ("Version","Stage","Eligible","MAE (min)","Reference","Missing ranges"), [
            (version,name,str(m['n']),_number(m['mae_minutes']),m.get('basis',UNKNOWN),
             str(m['n']-m['range_n']))
            for version,values in accuracy.get('concurrent',{}).items()
            for name,m in values.get('milestones',{}).items() if m.get('first_complete') or m.get('disputed')]
    yield "Completed stages · pooled history", ("Stage", "Samples", "MAE (min)", "Same origins · legacy MAE (min)", "In range"), [
        (name, str(m["n"]), _number(m["mae_minutes"]), _number(m["legacy_mae_minutes"]),
         f'{m["covered"]} / {m["range_n"]}' if m["range_n"] else UNKNOWN)
        for name, m in accuracy.get("milestones", {}).items() if m["first_complete"] is not None]


def _md(value):
    # Keep each untrusted label in its own table cell and disable links and raw HTML.
    clean = escape(" ".join(value.splitlines()), quote=False)
    return re.sub(r"([\\`*_\[\]|~])", r"\\\1", clean)


def markdown(row, accuracy):
    saved, status, progress, slots = _overview(row)
    lines = ["# Mandatory package · " + _date(row["stages"][0]["eta"], True), "",
             f"**{_md(status)}** · {saved}", "", CAUTION, ""]
    lines.extend(f"- **Warning** · {_md(w)}" for w in row["warnings"])
    lines.extend(["", progress, "",
                  f'Aggregate decisions/s · {_number(row["rate"])} observed · '
                  f'{_number(row["prediction"])} next 30 min average', "", slots, "",
                  f'Legacy ETA · {_date(row["legacy"])}', "", RANGE_NOTE])
    for title, headers, rows in _tables(row, accuracy):
        if rows:
            lines.extend(["", "## " + title, "", " | ".join(headers), " | ".join(["---"] * len(headers))])
            lines.extend(" | ".join(map(_md, cells)) for cells in rows)
    return "\n".join(lines) + "\n"


def _tracks(row):
    """Align all stage estimates to the same local timeline."""
    stages = row["stages"]
    times = [row["at"]] + [s[k] for s in stages for k in ("low", "eta", "high") if s[k] is not None]
    start, span = min(times), max(times) - min(times) or 1

    def position(at):
        return f"{100 * (at - start) / span:.2f}%"

    for stage in stages:
        point = stage["eta"]
        if point is None:
            yield ""
            continue
        if stage['low'] is None or stage['high'] is None:
            yield f'<span aria-hidden="true" class="track"><b style="left:{position(point)}"></b></span>'
            continue
        low = stage["low"]
        high = stage["high"]
        yield (f'<span aria-hidden="true" class="track"><i style="left:{position(low)};'
               f'width:{100 * (high - low) / span:.2f}%"></i><b style="left:{position(point)}"></b></span>')


def _table(title, headers, rows, tracks=None):
    parts = [f'<div class="scroll" tabindex="0" role="region" aria-label="{title}"><table><thead><tr>']
    parts.extend(f'<th scope="col">{h}</th>' for h in headers)
    parts.append('</tr></thead><tbody>')
    for cells in rows:
        mark = next(tracks) if tracks else ""
        parts.append(f'<tr><th scope="row">{escape(cells[0])}{mark}</th>')
        for cell in cells[1:]:
            flag = ' class="risk"' if cell.lower() in {"miss", "at risk", "blocked", "stale", "infeasible", "hypothetical", "unknown", "disputed", "no range"} else ""
            parts.append(f"<td{flag}>{escape(cell)}</td>")
        parts.append("</tr>")
    return "".join(parts) + "</tbody></table></div>"


def _plot(label, times, values, fmt):
    observed = [v for v in values if v is not None]
    if len(observed) < 2 or times[-1] == times[0]:
        return f"<figure><figcaption>{label}</figcaption>Waiting for observations</figure>"
    low, high = min(observed), max(observed)
    # Preserve time gaps. Missing readings break the line.
    points = []
    command = "M"
    for at, value in zip(times, values):
        if value is None:
            command = "M"
            continue
        x = 480 * (at - times[0]) / (times[-1] - times[0])
        y = 40 if high == low else 76 - 72 * (value - low) / (high - low)
        points.append(f"{command}{x:.1f} {y:.1f}")
        command = "L"
    return f"""<figure><figcaption>{label} · {fmt(low)} – {fmt(high)}</figcaption>
<svg viewBox="0 0 480 80" preserveAspectRatio="none" aria-hidden="true">
<path d="{' '.join(points)}" vector-effect="non-scaling-stroke"/></svg>
<small>{_date(times[0])} → {_date(times[-1])}</small></figure>"""


def _history(row, history):
    recent = [*history[-95:], row]
    if len(recent) < 2:
        return "<p>The next observation will start the trend.</p>"
    times = [r["at"] for r in recent]
    estimates = [r["stages"][0]["eta"] for r in recent]
    finish = _plot("Mandatory finish", times, estimates, _date)
    rate = _plot("Observed decisions/s", times, [r["rate"] for r in recent], _number)
    rows = [(_date(r["at"]), _date(r["stages"][0]["eta"]), _number(r["rate"]), _number(r["prediction"]))
            for r in reversed(recent)]
    table = _table("Forecast history", ("Snapshot", "Mandatory ETA", "Observed decisions/s",
                                        "Next 30 min decisions/s"), rows)
    return (f'<div class="pair">{finish}{rate}</div><details>'
            f'<summary>View {len(rows)} snapshots, newest first</summary>{table}</details>')


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edf2f5;color:#112c40;font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:clamp(12px,3vw,32px)}
header,article,.pair{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}
header{align-items:center;margin-bottom:14px;grid-template-columns:auto 1fr}
header strong{border-left:7px double #007761;padding-left:10px;letter-spacing:.08em;text-transform:uppercase}
header div{text-align:right}
small,header div{color:#415b6b;font-size:.88rem}
article,section{padding:18px 22px;background:white;border-radius:12px;margin-bottom:14px}
article{background:#112c40;color:white;align-items:center}
article div{min-width:0}
h1,h2,p,figure{margin:0}
h1,figcaption{font-size:.95rem;font-weight:650}
h1{color:#83efcd;letter-spacing:.04em;text-transform:uppercase}
article strong{font-size:clamp(1.6rem,4vw,2.5rem);letter-spacing:-.03em}
article small{display:block;color:#c7dbe6;margin-top:6px}
article b{font-size:1.2rem;color:#83efcd}
progress{display:block;width:100%;height:11px;accent-color:#35cca5;margin:9px 0}
h2{font-size:1.08rem;margin-bottom:8px}
.risk,aside{color:#8f3108;font-weight:650;background:#fff0d7}
aside{border-left:4px solid #b94410;padding:10px 14px;margin-bottom:14px;overflow-wrap:anywhere}
.scroll{overflow:auto;max-height:26rem}
table{border-collapse:collapse;width:100%;text-align:left;font-size:.9rem}
td,th{padding:8px;vertical-align:top;border-top:1px solid #dce5ea;overflow-wrap:break-word}
thead th{background:#edf4f7;color:#395365;position:sticky;top:0;z-index:1}
th{font-weight:650}
tbody th{min-width:8rem}
.track,.track i{display:block;background:#dce5ea;height:6px;border-radius:4px}
.track{position:relative;margin:7px 4px}
.track i{position:absolute;background:#5ac9ae}
.track b{position:absolute;background:#075146;top:-2px;margin-left:-5px;width:10px;height:10px;border-radius:50%}
svg{height:76px;width:100%;display:block;background:linear-gradient(#eaf7f3,#fff)}
path{stroke:#007361;stroke-width:2;fill:none}
summary{cursor:pointer;color:#075e91;padding-top:10px}
:focus-visible{outline:3px solid #1373b4;outline-offset:-3px}
@media(max-width:760px){
  header,article,.pair{grid-template-columns:minmax(0,1fr);gap:8px}
  header div{text-align:left}
  article,section{padding:14px}
  td,th{min-width:7rem}
}
@media print{body{background:white}article,section{break-inside:avoid}.scroll{max-height:none}}
"""


def html_page(row, history, accuracy):
    saved, status, progress, slots = _overview(row)
    alerts = "".join(f"<aside>{escape(w)}</aside>" for w in row["warnings"])
    tables = []
    for title, headers, rows in _tables(row, accuracy):
        if rows:
            timeline = title == "Stage timeline"
            note = f"<small>Dots mark estimated finish times on a shared scale. {RANGE_NOTE}</small>" if timeline else ""
            table = _table(title, headers, rows, _tracks(row) if timeline else None)
            tables.append(f"<section><h2>{title}</h2>{table}{note}</section>")
    bar = ""
    if row["total"]:
        bar = (f'<progress aria-label="Mandatory motor decisions" '
               f'value="{row["decisions"]}" max="{row["total"]}"></progress>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Campaign ETA · The Impossible Olympics</title><style>{_STYLE}</style></head>
<body><main><header><strong>The Impossible Olympics</strong><div>{saved}<br>{CAUTION}</div></header>
{alerts}<article><div><h1>Mandatory package ETA</h1><strong>{_date(row["stages"][0]["eta"], True)}</strong>
<p>{escape(status)}</p><small>Legacy ETA · {_date(row["legacy"])}</small></div>
<div>{progress}{bar}<p><b>{_number(row["rate"])}</b> observed · <b>{_number(row["prediction"])}</b> next 30 min average</p>
<small>Aggregate decisions/s</small><small>{slots}</small></div></article>
{''.join(tables[:2])}<div class="pair">{''.join(tables[2:])}</div>
<section><h2>Forecast history</h2>{_history(row, history)}</section></main></body></html>"""
