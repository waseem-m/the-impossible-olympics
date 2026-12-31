"""Predeclared descriptive comparisons for the isolated, supplementary study."""
from collections import Counter
from contextlib import closing
from math import sqrt, isfinite
from statistics import fmean
import sqlite3

from .safety import data, digest, readonly, require, science, sha
from .panel import BATCH, COUNTS, LABEL, validate_registration
from .roster import verify_entry


def groups(entries):
    """id, role, athlete-to-reference pairs. Each cohort is indivisible."""
    trials = []
    for event, control in (("cat-running","cat-exhibition-blitz"),("cat-hurdles","cat-hurdles-vault"),
                           ("biped-running","biped-tempo"),("biped-hurdles","biped-hurdles-spring")):
        ids = [e["id"] for e in entries if e["event"]==event and e.get("comparison") is None
               and e["priority"]==1]
        require(control in ids,"Presentation anchor missing")
        trials.append(dict(name=event+" representatives", role="deployment", event=event,
                           pairs=[[i,control] for i in ids]))
    for cohort,arms,seeds in [
            ("original-12.8",("Blitz","Atlas","Jolt"),range(40011,40124,16)),
            ("endurance",("Blitz","Atlas","Jolt"),(101,67112,67129)),
            ("tier1-cat",("T1","T5","T6"),(101,67112,67129)),
            ("tier1-biped",("T1","T5","T6"),(86201,86202,86203)),
            ("geometry",("familiar","randomized"),(207731,207732,207733))]:
        mapped = {}
        for e in entries:
            if cohort.startswith("tier1-"):
                if not e.get("tier1_arm") or e["event"]!=cohort.split("-")[1]+"-running":
                    continue
                arm=e["tier1_arm"]
            else:
                if e.get("comparison")!=cohort:
                    continue
                arm=e["arm"]
            require((e["seed"],arm) not in mapped,"Duplicate seed or arm")
            mapped[e["seed"],arm]=e["id"]
            event=e["event"]
        require(set(mapped)=={(s,a) for s in seeds for a in arms},"Partial matched cohort")
        trials.append(dict(name=cohort,role="paired training seeds",event=event,
                           pairs=[[mapped[s,a],mapped[s,arms[0]]] for s in seeds for a in arms],
                           arms=list(arms),seeds=list(seeds)))
    for name,ids in (("20 s pilot",[f"cat-pilot-{a}" for a in ("blitz","atlas","jolt")]),
                     *[(p,[f"biped-{p}-{tag}" for tag in ("selected","final")])
                       for p in ("walker1","walker3")]):
        trials.append(dict(name=name,role="deployment",event=ids[0].split("-")[0]+"-running",
                           pairs=[[i,ids[0]] for i in ids]))
    require({i for t in trials for i,j in t["pairs"]}=={e["id"] for e in entries},"Roster incomplete")
    return trials


def wilson(n,k):
    z=1.95996398454
    mid=(k+z*z/2)/(n+z*z)
    span=z*sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return f"{100*(mid-span):.1f}–{100*(mid+span):.1f}%"


def metrics(a,b):
    def fingerprint(r):
        return [r[k] for k in ("key","tier","distance","physics","start")]+[
            r.get("sections"),r.get("layout")]
    require(a and list(map(fingerprint,a))==list(map(fingerprint,b)),"Not paired")
    for r in a+b:
        require(r["physics"] and r["start"] and (r.get("sections") is not None or r.get("layout"))
                and r["distance"]>0 and isfinite(r["metres"]) and type(r["finish"]) is bool
                and (r["time"] is not None and r["time"]>0 and isfinite(r["time"])
                     if r["finish"] else r["time"] is None and r.get("failure")), "Invalid result")
    ok=[x for x in a if x["finish"]]
    paired=[(x,y) for x,y in zip(a,b,strict=True) if x["finish"] and y["finish"]]
    delta=fmean(x["distance"]/x["time"]-y["distance"]/y["time"] for x,y in paired) if len(paired)>=20 else None
    failures=Counter(x["failure"] for x in a if not x["finish"])
    return [f"{len(ok)}/{len(a)}",wilson(len(a),len(ok)),
            round(fmean(r["distance"]/r["time"] for r in ok),3) if ok else None,
            round(fmean(min(1,max(0,r["metres"]/r["distance"])) for r in a),3),
            round(100*(len(ok)-sum(r["finish"] for r in b))/len(a),2),
            len(paired),round(delta,3) if delta is not None else None,
            ", ".join(f"{k} {v}" for k,v in sorted(failures.items()))]


def load_rows(root, db, spec, seal, auth, entry, n):
    verify_entry(entry)
    record=entry["record"]
    file=root.parents[1]/record.get("weights",record["path"])
    require(sha(file)==entry["sha256"],"Changed checkpoint")
    result=[]
    for offset in range(0,224,BATCH):
        uid=digest([seal,entry["id"],n,offset])
        job=db.execute("SELECT * FROM batches WHERE id=? AND status='done'",(uid,)).fetchone()
        require(job is not None,"Missing packet")
        file=root/"receipts"/(job["packet"]+".json")
        raw=data(file)
        owner=raw["owner"]
        require(sha(file)==job["packet"]==digest(raw) and tuple(raw["authorization"])==auth
                and (owner["id"],owner["token"],owner["seal"],owner["athlete"],
                     owner["length"],owner["offset"])==(uid,job["token"],seal,entry["id"],n,offset),
                "Supplementary receipt ownership")
        require(len(raw["rows"])==BATCH, "Partial result")
        result.extend(raw["rows"])
    require([{"tier":r["tier"],"key":r["key"]} for r in result]==spec["panel"]
            and all(r["distance"]==n*spec["cards"][entry["event"]]["line"] for r in result),
            "Incorrect course")
    return result


def collect(workspace, expected):
    root=workspace/"rl-presentation-local/supplement"
    spec=data(root/"registration.json")
    require(digest(spec)==expected, "Registration changed")
    validate_registration(workspace,spec)
    index={e["id"]:e for e in spec["roster"]["entries"]}
    cards=[]
    with closing(readonly(root/"work.sqlite")) as db:
        db.row_factory=sqlite3.Row
        completed={k for k,c in db.execute(
            "SELECT athlete,count(*) FROM batches WHERE seal=? AND status='done' GROUP BY athlete",
            (expected,)) if c==28}
        for g in spec["comparisons"]:
            ids={i for i,j in g["pairs"]}
            if not ids <= completed:
                continue
            auth=science(workspace)
            rows=[]
            poses={}
            for length in (1,2):
                results={i:load_rows(root,db,spec,expected,auth,index[i],length) for i in ids}
                for i,j in g["pairs"]:
                    for r in results[i]:
                        require(r["start"]==poses.setdefault(r["key"],r["start"]), "Reset mismatch")
                    for tier in ("all",*COUNTS):
                        a,b=([r for r in results[key] if tier=="all" or r["tier"]==tier] for key in (i,j))
                        rows.append([i,j,a[0]["distance"],tier,*metrics(a,b)])
            require(science(workspace)==auth,"Revoked before summary")
            cards.append(dict(title=f"{LABEL} · {g['name']} · {spec['protocol']} · {spec['revision']}",
                              priority=3,status="supplementary", note=g["role"]+" · Descriptive only. "
                              "Intervals cover scenarios per deployment. Paired speed needs 20 joint finishes.",
                              columns=["Athlete","Reference","m","Tier","Finished","95% interval","Finishers m/s",
                                       "Progress","Δ pp","Joint","Paired Δ m/s","Failures"],
                              rows=rows,sources=[expected]))
    return cards
