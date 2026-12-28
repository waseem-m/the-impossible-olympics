"""Small disjoint simulator rehearsal for an independently accounted slot.

It has no write path to the panel, the official queue, or goal selection.
Run in the same bound environment as worker_v2 with the registered simulator.
"""
from types import SimpleNamespace

from . import panel, roster, scoring, summary
from .safety import data, digest, require, science, sha


def rehearsal_cases(workspace, spec):
    proposed = [dict(c,key=c["key"]+(1<<44)) for c in spec["panel"]]
    confirmations=data(workspace/panel.LOCAL/panel.VERSION/"protocol.json")["confirmation"]
    keys=[key for parts in confirmations.values() for block in parts for key in block]
    panel.disjoint(proposed,keys+[c["key"] for c in spec["panel"]])
    return [next(c for c in proposed if c["tier"]==tier) for tier in panel.COUNTS]


def prove(workspace, *, permit, compatibility):
    require(permit(), "Isolated pilot capacity required")
    auth=science(workspace)
    require(list(auth)==compatibility["permission"] and
            scoring.verify(workspace)["registration"]==compatibility["registration"],
            "Rehearsal revision changed")
    spec=data(workspace/"rl-presentation-local/supplement/registration.json")
    cases=rehearsal_cases(workspace,spec)
    batch=SimpleNamespace(workspace=workspace,spec=spec)
    roster_by_id={r["id"]:r for r in spec["roster"]["entries"]}
    trials={}
    for name in scoring.ORDER[:4]:
        cohort=next(g for g in spec["comparisons"] if g["name"]==name)
        event=cohort["event"]
        for n in (1,2):
            ref=None
            for uid in sorted({who for pair in cohort["pairs"] for who in pair}):
                require(permit(),"Capacity withdrawn")
                actor=roster_by_id[uid]
                roster.verify_entry(actor)
                rec=actor["record"]
                src=workspace/rec.get("weights",rec["path"])
                require(sha(src)==actor["sha256"],"Wrong actor")
                judge=scoring._judge(batch,actor,n)
                rows=[]
                for case in cases:
                    require(permit(),"Capacity withdrawn")
                    row=judge(case)
                    require(row["distance"]==spec["cards"][event]["line"]*n and
                            row["key"]==case["key"],"Rehearsal mismatch")
                    rows.append(dict(row,tier=case["tier"]))
                summary.metrics(rows,ref or rows)
                ref=ref or rows
                trials[f"{uid}/{n}"]=digest(rows)
                require(sha(src)==actor["sha256"],"Changed actor")
    require(len(trials)==40 and permit() and science(workspace)==auth,"Incomplete rehearsal")
    return dict(gate="pilot",passed=True,compatibility=digest(compatibility),skips=0,
                actual_simulator=True,completed_cohorts=4,generic_starts=0,events=4,
                both_lengths=True,checks=len(trials)*len(cases),roster=digest(trials),
                namespace=digest(cases))
