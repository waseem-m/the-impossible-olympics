"""One fresh champion panel after discovery; training-method results stay in paired cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import ROOT, contestant
from refinement.evaluation import check_physics, earth_trial, records
from refinement.residual import trial
from overnight import academy_access, bench, cat, control, headroom, hybrid
from tier1.common import read, save, sha, stamp, write_csv
from tier1_improvement.hurdle_gae import judge

KEYS=range(98599000,98599096)
EARTH_STUDIES=("a","leap","rate","rate-long","reuse","clip","anchor")


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def best(rows, distance, name="name"):
    def value(r):
        qualifying=int(r["finishes"])>=.90*int(r["n"])
        # Prefer pace if the candidate clears the minimum reliability threshold.
        return qualifying, float(r[distance]) if qualifying else int(r["finishes"]), int(r["finishes"]), float(r[distance])
    return max(sorted(rows,key=lambda r:(r[name],int(r["age"]))),key=value)


def manifest(base):
    selected=[]
    for k in (*EARTH_STUDIES,"gae","gae-long"):
        ev=base/("overnight-eval-a-v2" if k=="a" else f"overnight-eval-{k}")
        if not (ev/"complete.json").is_file():
            continue
        reg=read(ev/"registration.json")
        rr=[r for r in table(ev/"summary.csv") if r["split"]=="development"
            and int(r["age"]) in reg["common"] and int(r["age"])>0]
        if not rr:
            continue
        if k.startswith("gae"):
            picked=[max((r for r in rr if r["name"].startswith(prefix) is fixed),
                        key=lambda r:(int(r["finishes"]),-float(r["seconds"] or "inf"),-int(r["age"])))
                    for prefix,fixed in (("fixed-",False),("fixed-",True))]
        else:
            picked=[best(rr,"distance")]
        for hit in picked:
            group={str(r["item"]["sha256"]):r["item"] for r in read(ev/"development.json")}
            item=group[hit["checkpoint"]]
            selected.append(dict(**item,study=k,category="hurdle" if k.startswith("gae") else "earth"))
    for k,category in (("joint-target","earth"),("pace","earth"),("pace-long-v2","earth"),("hurdle-access-v4","hurdle"),("self-starts","hurdle"),("academy-access","hurdle"),
                       ("switch","switch"),("headroom","switch"),("cat-v3","cat"),("cat-timing","cat")):
        p=base/f"overnight-{k}"
        if not (p/"complete.json").is_file() or not (p/"registration.json").is_file():
            continue
        reg=read(p/"registration.json")
        if category=="earth":
            rows=[r for r in table(p/"development.csv") if r["age"] and int(r["age"])>0]
            selected_rows=[best(rows,"metres")]
        elif category=="hurdle":
            rows=[r for r in table(p/"development.csv") if r["age"] and int(r["age"])>0 and r["panel"]=="pooled"]
            selected_rows=[max(rows,key=lambda r:(int(r["finishes"]),-float(r["seconds"] or "inf"),-int(r["age"])))]
        else:
            rows=table(p/("dev.csv" if k=="cat-v3" else "development.csv"))
            groups={}
            for r in rows:
                if r["age"] and int(r["age"])>0 and r["event"]!="earth":
                    name=r.get("name") or r["seed"]+"-"+r["variant"]
                    groups.setdefault((name,r["age"]),[]).append(r)
            # Every disturbance has the same number of starts. No event can be chosen after scoring.
            selected_rows=[max(groups.values(),key=lambda g:(sum(int(r["finishes"]) for r in g),
                              fmean(float(r["metres" if category=="switch" else "corrected"]) for r in g),
                              -int(g[0]["age"])))[0]]
        for row in selected_rows:
            age=int(row["age"])
            if k in ("joint-target","pace","pace-long-v2"):
                name=row["name"]+"-"+row["variant"]
                rec=reg["jobs"][0]["record"]
            elif k in ("switch","headroom"):
                name=row["seed"]+"-"+row["variant"]
                rec=reg["jobs"][0]["record"]
            elif k=="self-starts":
                name=row["name"]
                rec=reg["parent"]
            elif k in ("hurdle-access-v4","academy-access"):
                name=row["name"]
                rec=next(j["parent"] for j in reg["jobs"] if str(j["seed"])==name.split("-",1)[0])
            else:
                name=row["name"]
                rec=reg["parents"][cat.PARENTS[cat.SEEDS.index(int(name.split("-",1)[0]))]]
            storage=f"age-{age:04}" if category=="hurdle" else f"age-{age:03}"
            source=(base/"overnight-switch") if k=="headroom" and name.endswith("-uniform") else p
            suffix=name
            if k=="self-starts":
                seed,tag=name.split("-",1)
                source=base/"overnight-hurdle-access-v4" if tag=="whole" else p/tag
                suffix=f"{seed}-{'whole' if tag=='whole' else 'mixed'}"
            if k=="cat-timing" and name.endswith("-school"):
                source=base/"overnight-cat-v3"
                suffix=name.replace("-school","-"+reg["rule"])
            weights=source/suffix/storage/"policy.pt"
            selected.append(dict(name=name,category=category,study=k,path=str(weights),record=rec,age=age,sha256=sha(weights)))
    for category, names in (("earth", bench.EARTH),("hurdle",bench.HURDLE),("switch",("Switch","Flux")),
                            ("cat",cat.PARENTS)):
        for n,rec in records(names).items():
            selected.append(dict(name=n,category=category,study="frozen",path=str(ROOT/rec["path"]),
                                 record=rec,sha256=rec["checksum"],age=None))
    for r in selected:
        assert sha(Path(r["path"]))==r["sha256"]
    return selected


def score(job):
    item, keys=job
    clock=monotonic()
    kind=item["category"]
    p,rec=Path(item["path"]),item["record"]
    action=contestant(rec) if item["age"] is None else actor(p)
    if kind=="earth":
        if item["study"] in ("joint-target","pace","pace-long-v2"):
            variant=item["name"].split("-",1)[-1]
            factory = hybrid.JointLane if item["study"]=="joint-target" else control.CorrectionLane
            rows=[trial(rec,hybrid.EARTH_PARENT,k,"earth",action,variant,factory=factory) for k in keys]
        else:
            rows=[earth_trial(action,rec,k) for k in keys]
    elif kind=="hurdle":
        if item["study"]=="academy-access":
            result=academy_access.score((item["name"],item["age"],rec,p,keys))
            return dict(item=item,rows=result["rows"],seconds=result["worker_seconds"])
        rows=[judge(p,rec["recipe"],k,panel) for panel in bench.PANELS for k in keys]
    elif kind=="switch":
        if item["study"] in ("switch","headroom"):
            variant=item["name"].split("-",1)[-1]
            factory=headroom.HeadroomLane if variant=="wide" else control.TimingLane
            rows=[trial(rec,control.SWITCH_PARENT,k,event,action,variant,factory=factory)
                  for event in control.SWITCH_EVENTS for k in keys]
        else:
            rows=[earth_trial(action,rec,k,event) for event in control.SWITCH_EVENTS for k in keys]
    else:
        return dict(item=item,**cat.score((rec,p,item["name"],item["age"],keys)))
    return dict(item=item,rows=rows,seconds=monotonic()-clock)


def interval(a,b):
    d=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(98599)
    v=d[rng.integers(len(d),size=(4096,len(d)))].mean(axis=1)
    lo,hi=np.percentile(v,[2.5,97.5])
    return float(d.mean()),float(lo),float(hi)


def result(raw):
    references={}
    champion={"earth":"length/usual0/4096","hurdle":"horizon/wide/1536","switch":"Switch","cat":cat.PARENTS[0]}
    for g in raw:
        i=g["item"]
        if i["name"]==champion[i["category"]] and i["study"]=="frozen":
            references[i["category"]]=g
    data=[]
    for g in raw:
        item=g["item"]
        kind=item["category"]
        ref=references[kind]
        survival=dict(earth="survive",hurdle="legal",switch="survive",cat="fall")[kind]
        legal=lambda r: int(not r[survival] if kind=="cat" else r[survival])
        metric="corrected" if kind=="cat" else "metres"
        for axis in dict.fromkeys(r.get("panel",r.get("event")) for r in g["rows"]):
            rows=sorted((r for r in g["rows"] if r.get("panel",r.get("event"))==axis),key=lambda r:r["key"])
            control_rows=sorted((r for r in ref["rows"] if r.get("panel",r.get("event"))==axis),key=lambda r:r["key"])
            assert [(r["key"],r["start"]) for r in rows]==[(r["key"],r["start"]) for r in control_rows]
            assert [r["physics"] for r in rows]==[r["physics"] for r in control_rows]
            f,l,h=interval([legal(r) for r in rows],[legal(r) for r in control_rows])
            d,dl,dh=interval([r[metric] for r in rows],[r[metric] for r in control_rows])
            dual=[(x["time"],y["time"]) for x,y in zip(rows,control_rows) if legal(x) and legal(y)] if kind=="hurdle" else []
            data.append(dict(category=kind,study=item["study"],athlete=item["name"],age=item["age"],panel=axis,
                             reference=ref["item"]["name"],n=len(rows),finishes=sum(map(legal,rows)),
                             metres=fmean(r[metric] for r in rows),finish_pct_delta=100*f,finish_ci_low=100*l,
                             finish_ci_high=100*h,metres_delta=d,metres_ci_low=dl,metres_ci_high=dh,
                             joint_legal=len(dual) if kind=="hurdle" else None,
                             shared_success_seconds_delta=fmean(a-b for a,b in dual) if dual else None,
                             commands=sum(r["commands"] for r in rows),checkpoint=item["sha256"]))
    return data


def main(workers):
    out=artifacts("overnight-finalists-v2",expected=512<<20)
    out.mkdir()
    started=monotonic()
    players=manifest(out.parent)
    save(out/"registration.json",dict(keys=list(KEYS),players=players,code=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),selection="one development finalist per engineering study; "
        "for GAE one per rate; no first independent panel consulted",
        uncertainty="paired percentile bootstrap across reset keys for fixed athletes only",started=stamp()))
    # Parallelize disjoint subsets of the same athlete, preserving per-key ordering.
    with ProcessPoolExecutor(workers) as pool:
        pieces=list(pool.map(score,[(p,KEYS[s:s+24]) for p in players for s in range(0,len(KEYS),24)]))
    full=[]
    for j,p in enumerate(players):
        matched=pieces[j*4:j*4+4]
        assert all(x["item"]==p for x in matched)
        full.append(dict(item=p,rows=[r for x in matched for r in x["rows"]],seconds=sum(x["seconds"] for x in matched)))
    save(out/"independent.json",full)
    data=result(full)
    write_csv(out/"independent.csv",data)
    save(out/"complete.json",dict(careers=len(players),commands=sum(r["commands"] for r in data),
         seconds=monotonic()-started,worker_seconds=sum(g["seconds"] for g in full),finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    main(a.workers)
