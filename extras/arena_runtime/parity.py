"""Independent regression check against a recorded Arena manifest. Never used in a live race."""
import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from arena_runtime.engine import hash_arrays
from arena_runtime.race import Race
from arena_runtime.registry import Registry
from arena_runtime.settings import Ticket


def check(row):
    name = {"Stride I":"Stride 1"}.get(row["name"],row["name"])
    ticket = Ticket(event=row["game"],names=(name,),key=row["key"])
    race = Race(ticket,registry)
    result = race.finish()["lanes"][0]
    lane, = race.lanes
    q = np.stack(lane.q)
    x = np.array(lane.xy)[:,0] if ticket.pool else q[:,0]-lane.e.x0
    actual = dict(policy=result["weights"],trace=hash_arrays(q,x),initial=result["initial"],
            metres=result["metres"],stop=result["stop_ms"]/1000.,valid=result["legal"],
            fall=result["fall"],hits=sum(r["hit"]>=0 for r in result["bars"]),
            jumps=sum(r["jump"] for r in result["bars"]))
    return [ticket.event,name,ticket.key,[k for k,v in actual.items() if v!=row[k]]]


def audit(file,workers):
    global registry
    registry = Registry()
    rows = json.loads(Path(file).read_text())["races"]
    assert len(rows)>0 and len({(r["name"],r["game"],r["key"]) for r in rows})==len(rows)
    with get_context("fork").Pool(workers) as pool:
        results = list(pool.imap(check,rows))
    errors = [r for r in results if r[-1]]
    if errors:
        raise AssertionError(errors[:15])
    print("Native integration matches the complete offline manifest",len(rows),Counter(r[0] for r in results))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    audit(a.file,a.workers)
