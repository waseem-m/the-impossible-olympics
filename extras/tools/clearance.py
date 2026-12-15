"""Post-lock sensitivity only. Never rescore a race or use these data for selection.

Count complete runs whose seven official jumps are also clear along the
specified joint interpolation. Repeat the check on both full hurdle films.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUND = ROOT/"results/checks/ground"
OUT = GROUND.with_name("clearance")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fold(runs, bars):
    """Repeated flags within an already incomplete race cannot reduce the count."""
    by_start = defaultdict(dict)
    def identity(r):
        return r["task"], r["label"], r["source"], int(r["key"])
    for b in bars:
        row = by_start[identity(b)]
        j = int(b["bar"])
        assert 1 <= j <= 7 and j not in row
        status = b["interpolation"]
        assert status in ("separated", "overlap", "unresolved", "")
        assert bool(status) == bool(int(b["verified"]))
        row[j] = status
    totals = defaultdict(list)
    for r in runs:
        t, label, source, key = identity(r)
        tests = by_start.pop((t,label,source,key))
        assert len(tests) == 7 and sum(map(bool,tests.values())) == int(r["jumps"])
        official = int(r["finish"]) == 1 and int(r["jumps"]) == 7
        bounded = official and all(s == "separated" for s in tests.values())
        totals[t,label,source].append((key, int(official), int(bounded),
            list(tests.values()).count("overlap"),list(tests.values()).count("unresolved")))
    assert not by_start
    result = []
    for (task,label,source), rows in sorted(totals.items()):
        assert len(rows) == len(set(r[0] for r in rows))
        bad = sorted(k for k,ok,clear,_,_ in rows if ok and not clear)
        result.append(dict(task=task,label=label,source=source,n=len(rows),
            all_seven=sum(r[1] for r in rows),also_separated=sum(r[2] for r in rows),
            flagged=sum(r[3] for r in rows),unresolved=sum(r[4] for r in rows),
            affected_starts=" ".join(map(str,bad))))
    return result


def filmed():
    import numpy as np
    from extra_meet import Ticket
    from field_film import verify_race
    from geometry import axes,distance
    from tools.between import sweep
    rows = []
    for task in ("cat","walk"):
        p = ROOT/"films"/("race-"+task+".json")
        d = json.loads(p.read_text())
        assert digest(p.with_suffix(".mp4")) == d["sha256"]
        ticket = Ticket(**d["data"]["ticket"])
        assert ticket.key == 81001 and ticket.task == task
        race, record = verify_race(ticket)
        try:
            assert record == d["data"]
            for lane in race.lanes:
                q = np.asarray(lane.q)
                a, radii, names, dt = axes(task, q)
                for b in lane.detail:
                    if not b["jump"]:
                        continue
                    x,h = b["x"],b["height"]
                    d0 = distance(a,radii,x,h)
                    assert float(d0.min()) >= -1e-8
                    rows.append(dict(task=task,key=ticket.key,athlete=lane.name,bar=b["bar"],
                        x=x,h=h,near_mm=float(d0.min()*1000),**sweep(task,q,x,h,d0)))
        finally:
            race.close()
    return rows


def main(check):
    from measure import export
    doc = json.loads((GROUND/"done.json").read_text())
    assert not doc["preview"] and all(digest(GROUND/k) == v for k,v in doc["files"].items())
    data = fold(table(GROUND/"runs.csv"),table(GROUND/"bar_distances.csv"))
    assert len(data) == 4 and all(row["n"]==100 for row in data)
    film = filmed()
    manifest = dict(ground=digest(GROUND/"done.json"),interpolation=digest(ROOT/"tools/between.py"),
        films={t:digest(ROOT/"films"/("race-"+t+".json")) for t in ("cat","walk")})
    if not check:
        OUT.mkdir(exist_ok=False)
        export(OUT/"sensitivity.csv",data)
        export(OUT/"films.csv",film)
        (OUT/"sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
    assert json.loads((OUT/"sources.json").read_text()) == manifest
    for file, expected in (("sensitivity",data),("films",film)):
        assert table(OUT/(file+".csv")) == [{k:str(v) for k,v in r.items()} for r in expected]
    for r in data:
        print(r["task"],r["label"],r["all_seven"],r["also_separated"])
    print(len(film),"filmed jumps checked,",sum(r["interpolation"]!="separated" for r in film),"flagged.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args().check)
