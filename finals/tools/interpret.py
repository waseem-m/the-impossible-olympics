"""Separate a change in sensitivity from an advantage in actual metres.

All arithmetic uses existing records. No policy training or model selection.
"""
import argparse
from batch import records
from evaluate import require_close
from results import group, profile, reduce_rows, table, TABLES, unique


def cohort(repeat):
    label="repeat_" if repeat else ""
    cells=records(TABLES/("repeat_cells.csv" if repeat else "cells_seed.csv"))
    expected=records(TABLES/("repeat_pairs.csv" if repeat else "seed_event.csv"))
    keys=unique([r for r in expected if r["cut"]=="finish"],"seed","event")
    items=[]
    for (seed,event,direction),rows in group(cells,"seed","event","direction").items():
        if event=="All":
            continue
        z={r["donor"]+r["controller"]:r for r in rows}
        assert set(z)=={"AA","JA","AJ","JJ"} and len(rows)==4
        row=dict(seed=seed,event=event,direction=direction)
        for k in ("stay","change","difference"):
            a,b,c,d=(float(z[cell][k]) for cell in ("AA","AJ","JA","JJ"))
            row[f"{k}_on_A"]=b-a
            row[f"{k}_on_J"]=d-c
            row[f"{k}_controller"]=(b-a+d-c)/2
            row[f"{k}_state"]=(c-a+d-b)/2
            row[f"{k}_interaction"]=d-c-b+a
            row[f"{k}_own_vs_handoff"]=(d+a-b-c)/2
        for tag in ("on_A","on_J","controller","state","interaction","own_vs_handoff"):
            require_close(row["change_"+tag]-row["stay_"+tag],row["difference_"+tag])
        items.extend([row,dict(row,event="All")])
    fields=list(row)[3:]
    data=reduce_rows(items+[dict(r,direction="Both") for r in items],
                     ["seed","event","direction"],fields)
    for r in data:
        k=keys[r["seed"],r["event"]]
        suffix={"Earth":"E","other":"X","Both":""}[r["direction"]]
        require_close(float(k["C"+suffix]),r["difference_controller"])
        require_close(float(k["S"+suffix]),r["difference_state"])
        if not suffix:
            require_close(float(k["I"]),r["difference_interaction"])
    assert len(data)==(16 if repeat else 8)*4*3
    table(label+"absolute_seed",data)
    table(label+"absolute_spread",profile(data,["event","direction"],fields))
    stats=table(label+"absolute",reduce_rows(data,["event","direction"],fields))
    for r in stats:
        if r["event"] in ("All","Sleepy"):
            print(label,r["event"],r["direction"],"Controller gap in unchanged, disturbed, difference (m)",
                [round(r[k+"_controller"],3) for k in ("stay","change","difference")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-only",action="store_true")
    a=p.parse_args()
    cohort(False)
    if not a.original_only:
        cohort(True)
