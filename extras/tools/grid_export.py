"""Produce a small local data source for the classroom viewer."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
from collections import defaultdict
from practice import ROOT,sha
from sweep import check,DEMO

COLUMNS=("h","n","jumps","fixed","hits","marker_cm","marker_se","crossed",
         "change_cm","change_se","gain","gain_se","rescued","lost")


def create(rows,source,dest,practice=False):
    db={}
    for row in rows:
        key=row["task"]+"/"+row["role"]
        obj=db.setdefault(key,dict(task=row["task"],role=row["role"],source=row["source"],points=[]))
        assert row["source"]==obj["source"]
        obj["points"].append({k:round(float(row[k]),7) for k in COLUMNS})
    for entry in db.values():
        pp=entry["points"]
        assert [p["h"] for p in pp]==sorted(set(p["h"] for p in pp))
        assert all(p["jumps"]-p["fixed"]==p["rescued"]-p["lost"] for p in pp)
        assert next(r for r in pp if r["h"]==12)["gain"]==0
        if not practice:
            assert len(pp)==33 and all(p["n"]==24 for p in pp)
    record=dict(hash=sha(source),practice=practice,data=db)
    dest.write_text("window.GRID="+json.dumps(record,separators=(",",":"),allow_nan=False)+";\n")
    print(len(db),"curves",dest)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--practice",type=Path)
    a=p.parse_args()
    if a.practice:
        f=a.practice/"summary.csv"
        with f.open() as h:
            create(list(csv.DictReader(h)),f,a.practice/"practice.js",True)
    else:
        create(check(DEMO),DEMO/"summary.csv",ROOT/"player"/"grid-data.js")

