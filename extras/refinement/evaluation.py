"""Select on a frozen common grid, then evaluate its committed shortlist."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts, workspace
from athlete_audit.benchmark import ROOT, contestant, geometry_hash, reader
from tier1.common import read, rows, save, sha, stamp, write_csv
from tier1.lane import Lane
from tier1.sprint import heat
from tier1_improvement.hurdle_gae import DESIGN, judge
from refinement import earth, hurdles

DESIGN_FILE=Path(__file__).with_name("protocol.json")
PROTOCOL=read(DESIGN_FILE)


def keys(split):
    k=PROTOCOL[split+"_keys"]
    return range(k["start"],k["start"]+k["count"])


def records(names):
    found={}
    for row in read(workspace()/"artifacts/athlete-audit-v1/registration.json")["records"]:
        for alias in [row,*row["aliases"]]:
            if alias["name"] in names:
                found[alias["name"]]=row
    assert set(found)==set(names)
    return found


def earth_trial(act, record, key, event="earth"):
    e=Lane("biped")
    sensor=physics=None
    def command(_):
        nonlocal physics,sensor
        if sensor is None:
            sensor,_=reader(record,e,20,running=True)
            physics=geometry_hash(e)
        return act(sensor())
    try:
        row, poses, _=heat(e,command,key,event,record=True)
        x=poses[:,0]-poses[0,0]
        def at(s):
            return float(x[min(round(s*125),len(x)-1)])
        return dict(**row,physics=physics,d2=at(2),d5=at(5),mid_speed=(at(15)-at(5))/10,
                    late_speed=(at(20)-at(15))/5, pitch_rms=float(np.sqrt(np.mean(poses[:,2]**2))))
    finally:
        e.close()


def measure(job):
    kind, item, split=job
    path=Path(item["path"])
    assert sha(path)==item["sha256"]
    panel_keys=((DESIGN["development_keys"] if kind=="B" else earth.REG["earth_keys"])
                if split=="historical" else keys(split))
    if kind=="B":
        rs=[judge(path,item["record"]["recipe"],k,panel)
            for k in panel_keys for panel in PROTOCOL["hurdle_panels"]]
    else:
        r=item["record"]
        act=contestant(r) if item["age"] is None else actor(path)
        rs=[earth_trial(act,r,k) for k in panel_keys]
    return dict(item=item,rows=rs)


def summarize(item, kind, split, rs, role):
    base=dict(name=item["name"],age=item["age"],split=split,role=role,checkpoint=item["sha256"],
              n=len(rs),commands=sum(r["commands"] for r in rs))
    if kind=="B":
        legal=[r["time"] for r in rs if r["legal"]]
        return dict(**base,finishes=len(legal),distance=fmean(r["metres"] for r in rs),
                    seconds=fmean(legal) if legal else None, prefix=fmean(r["prefix"] for r in rs),
                    **{mode:sum(r["failure"]==mode for r in rs) for mode in
                       ("contact","landing_fall","other_fall","timeout","missed_clearance")})
    return dict(**base,finishes=sum(r["survive"] for r in rs),distance=fmean(r["metres"] for r in rs),
                seconds=fmean(r["time"] for r in rs),d2=fmean(r["d2"] for r in rs),
                mid_speed=fmean(r["mid_speed"] for r in rs),late_speed=fmean(r["late_speed"] for r in rs),
                pitch_rms=fmean(r["pitch_rms"] for r in rs))


def check_physics(data):
    reference={}
    for entry in data:
        for r in entry["rows"]:
            name=(r["key"],r.get("panel",r.get("event")))
            actual=(r["start"],r["physics"],r.get("tape"))
            assert reference.setdefault(name,actual)==actual,name


def register(kind, root):
    reg=read(root/"registration.json")
    jobs=reg["jobs"]
    grid=PROTOCOL["selection_grid"][kind]
    sources={}
    for name in jobs:
        if kind=="B":
            old=hurdles.ARCHIVE/"fits"/name
            cfg=read(old/"config.json")["cfg"]
            sources[name]=(dict(recipe=cfg),{a:(old if a==1536 else root/name)/f"{a}.pt" for a in reg["ages"]})
        else:
            source=earth.ARCHIVE/f"earth-extension-{kind.lower()}-v1"/name
            start=300 if kind=="Leap" else 1000
            packet,_=earth.archive_state(source,start)
            record=packet["origin"]["parent"] or dict(schema="tier1",body="biped",view="")
            sources[name]=record,{a:(source if a==start else root/name)/f"age-{a:03}"/"policy.pt" for a in reg["ages"]}
    scored=[a for a in reg["ages"] if all(p[a].is_file() for _,p in sources.values())]
    assert scored
    fair=[a for a in scored if a in grid]
    assert fair
    data=[]
    for name,(rec,paths) in sources.items():
        for age in scored:
            p=paths[age]
            data.append(dict(name=name,age=age,path=str(p),sha256=sha(p),record=rec))
    names=PROTOCOL["hurdle_references" if kind=="B" else "earth_references"]
    frozen=[dict(name=n,age=None,path=str(ROOT/r["path"]),sha256=r["checksum"],record=r)
            for n,r in records(names).items()]
    return dict(jobs=jobs,common=scored,selection_ages=fair,items=data,frozen=frozen,verified_at=stamp(),
                protocol=sha(DESIGN_FILE),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())


def stitch(kind, roster, pool, out):
    # Use the same development panel as PR #32 for uninterrupted age curves.
    prior=workspace()/"the-impossible-olympics/docs/plans/extension-evidence"
    path=prior/("biped-gae/learning.csv" if kind=="B" else f"{kind.lower()}-learning.csv")
    history=[]
    for r in rows(path):
        if kind=="B":
            if r["panel"]!="all":
                continue
            history.append(dict(name=f'{r["seed"]}-{r["arm"]}',age=int(r["age"]),n=int(r["n"]),
                                finishes=int(r["legal"]),distance=float(r["mean_metres"])))
        elif r["group"]=="extended":
            history.append(dict(name=r["name"],age=int(r["age"]),n=int(r["n"]),
                                finishes=int(r["finishes"]),distance=float(r["metres"])))
    first=roster["common"][0]
    fresh=list(pool.map(measure,[(kind,i,"historical") for i in roster["items"]]))
    check_physics(fresh)
    save(out/"history-continuation.json",fresh)
    prior_index={(r["name"],r["age"]):r for r in history}
    for trace in fresh:
        i=trace["item"]
        metric=summarize(i,kind,"historical",trace["rows"],"curve")
        r={k:metric[k] for k in ("name","age","n","finishes","distance")}
        if i["age"]==first:
            assert r==prior_index[r["name"],first],(r,prior_index[r["name"],first])
        else:
            history.append(r)
    write_csv(out/"stitched.csv",history)
    return sum(v["commands"] for tr in fresh for v in tr["rows"])


def run(kind, workers):
    begun=monotonic()
    source=artifacts("three-hour-hurdles" if kind=="B" else "three-hour-earth-"+kind.lower())
    out=artifacts(f"three-hour-eval-{kind.lower()}")
    out.mkdir()
    roster=register(kind,source)
    save(out/"registration.json",roster)
    results=[]
    with ProcessPoolExecutor(workers) as pool:
        validation=list(pool.map(measure,[(kind,i,"validation") for i in roster["items"]]))
        check_physics(validation)
        save(out/"validation.json",validation)
        for v in validation:
            results.append(summarize(v["item"],kind,"validation",v["rows"],"curve"))
        selected={}
        scheduled=[]
        def score(r):
            return (r["finishes"], -(r["seconds"] or float("inf")) if kind=="B" else r["distance"], -r["age"])
        for n in roster["jobs"]:
            eligible=[r for r in results if r["name"]==n and r["age"] in roster["selection_ages"]]
            chosen=max(eligible,key=score)
            final=roster["common"][-1]
            selected[n]=dict(selected_age=chosen["age"],sha256=chosen["checkpoint"],common_last=final)
            for i in roster["items"]:
                if i["name"]==n and i["age"] in (chosen["age"],final):
                    scheduled.append(i)
        save(out/"selection.json",selected)
        independent=list(pool.map(measure,[(kind,i,"independent") for i in [*scheduled,*roster["frozen"]]]))
        check_physics(independent)
        save(out/"independent.json",independent)
        for v in independent:
            i=v["item"]
            if i["age"] is None:
                role="frozen"
            else:
                x=selected[i["name"]]
                role=("selected+last" if x["selected_age"]==x["common_last"] else
                      "selected" if i["age"]==x["selected_age"] else "last")
            results.append(summarize(i,kind,"independent",v["rows"],role))
        historic_commands=stitch(kind,roster,pool,out)
    write_csv(out/"summary.csv",results)
    if kind=="B":
        panels=[]
        for split,subset in (("validation",validation),("independent",independent)):
            for v in subset:
                for panel in PROTOCOL["hurdle_panels"]:
                    subset_rows=[r for r in v["rows"] if r["panel"]==panel]
                    panels.append(dict(panel=panel,**summarize(v["item"],kind,split,subset_rows,"panel")))
        write_csv(out/"panels.csv",panels)
    save(out/"complete.json",dict(seconds=monotonic()-begun,commands=sum(r["commands"] for r in results)+historic_commands,
                                  historical_commands=historic_commands,
                                  validation_commands=sum(r["commands"] for r in results if r["split"]=="validation"),
                                  independent_commands=sum(r["commands"] for r in results if r["split"]=="independent"),
                                  finished=stamp()))
    print(stamp(),kind,"matched selection and independent scoring complete",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=("A","B","Leap"))
    ap.add_argument("--workers",type=int,default=3)
    a=ap.parse_args()
    run(a.kind,a.workers)
