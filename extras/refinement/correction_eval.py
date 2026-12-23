"""Fixed-checkpoint evaluation for protected controllers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts
from tier1.common import read, save, sha, stamp, write_csv
from refinement.evaluation import PROTOCOL, records
from refinement.residual import DEV, DYNAMIC, INDEPENDENT, SWITCH_PARENT, trial

SWITCH_STRESS=("moon_ice","ice_moon")
SWITCH_REFS=("Switch","Flux","Leap")


def score(entry):
    spec,age,path,digest,events,keys,measure=entry
    if path is not None:
        assert sha(Path(path))==digest
    policy=actor(Path(path)) if path is not None else None
    # The athlete uses the same ungated command map in both Earth treatments.
    # Deployment scoring never uses either training reward.
    arm="baseline" if spec["variant"]=="economy" else spec["variant"]
    runs=[trial(spec["record"],spec["parent"],k,event,act=policy,arm=arm,measure=measure)
          for event in events for k in keys]
    return dict(name=spec["name"],seed=spec.get("seed"),variant=spec["variant"],age=age,
                checkpoint=digest,rows=runs)


def items(source, config):
    histories={}
    common=set(config["ages"])
    common_full=set()
    for spec in config["jobs"]:
        n=f'{spec["seed"]}-{spec["variant"]}'
        histories[n]=dict(spec,name=n)
        available={int(p.name.split("-")[1]) for p in (source/n).glob("age-*")
                   if (p/"complete.json").exists()}
        common_full=available if not common_full and len(histories)==1 else common_full & available
        common &= available
    assert common and common_full
    if max(common_full)>max(common):
        common.add(max(common_full))
    for age in sorted(common):
        for name,spec in histories.items():
            folder=source/name/f"age-{age:03}"
            digest=read(folder/"complete.json")["sha256"]
            yield spec,age,str(folder/"policy.pt"),digest


def metrics(results,split):
    for career in results:
        events=dict.fromkeys(r["event"] for r in career["rows"])
        for e in events:
            rows=[r for r in career["rows"] if r["event"]==e]
            n=len(rows)
            yield dict({k:career[k] for k in ("name","seed","variant","age","checkpoint")},
                split=split,event=e,n=n,finishes=sum(r["survive"] for r in rows),
                metres=fmean(r["metres"] for r in rows), alive_to_change=sum(r["reached"] for r in rows),
                first_two=fmean(r["response"] for r in rows),recovery=fmean(r["recovery"] for r in rows),
                mid_speed=fmean(r["mid_speed"] for r in rows),late_speed=fmean(r["late_speed"] for r in rows),
                d2=fmean(r["d2"] for r in rows),pitch=fmean(r["pitch_rms"] for r in rows),
                work=fmean(r["work"] for r in rows),loaded_slip=fmean(r["loaded_slip"] for r in rows),
                commands=sum(r["commands"] for r in rows))


def paired(end,baseline, event):
    l=[r for r in end if r["event"]==event]
    r=[r for r in baseline if r["event"]==event]
    if not l or not r:
        return None
    assert [(s["key"],s["start"],s["plan"]) for s in l]==[(s["key"],s["start"],s["plan"]) for s in r]
    delta=np.array([x["metres"]-y["metres"] for x,y in zip(l,r,strict=True)])
    choices=np.random.default_rng(190891).integers(len(l),size=(2000,len(l)))
    full=[(x,y) for x,y in zip(l,r,strict=True) if x["survive"] and y["survive"]]
    work_a,work_b=(sum(pair[i]["work"] for pair in full)/sum(pair[i]["metres"] for pair in full)
                   for i in (0,1)) if full else (0.,0.)
    return dict(event=event,n=len(l),candidate=sum(x["survive"] for x in l),ref=sum(y["survive"] for y in r),
                distance_delta=float(delta.mean()),distance_ci=np.quantile(delta[choices].mean(1),[.025,.975]).tolist(),
                joint_finishes=len(full),candidate_work_per_m=work_a,reference_work_per_m=work_b,
                wins=sum(a["survive"] and (not b["survive"] or a["metres"]>b["metres"])
                         for a,b in zip(l,r,strict=True)))


def run(kind,workers):
    begin=monotonic()
    source=artifacts("three-hour-correction-"+kind)
    out=artifacts("three-hour-correction-eval-"+kind)
    out.mkdir()
    config=read(source/"registration.json")
    earth=kind!="switch"
    events=("earth",) if earth else DYNAMIC
    training=list(items(source,config))
    if kind=="launch":
        prior=artifacts("three-hour-correction-earth")
        original=read(prior/"registration.json")
        original["jobs"]=[j for j in original["jobs"] if j["variant"]=="baseline"]
        original_items=list(items(prior,original))
        matched={i[1] for i in training}&{i[1] for i in original_items}
        training=[i for i in [*training,*original_items] if i[1] in matched]
    end=max(i[1] for i in training)
    verify_events=events if earth else (*events,*SWITCH_STRESS)
    verify_keys=config["independent"] if earth else range(INDEPENDENT.start,INDEPENDENT.start+48)
    names=PROTOCOL["earth_references"] if earth else SWITCH_REFS
    latest=[i for i in training if i[1]==end]
    frozen=[(dict(name=n,parent=n,variant="frozen",record=r),None,None,r["checksum"])
            for n,r in records(names).items()]
    save(out/"registration.json",dict(last=end,ref=kind,events=verify_events,keys=list(verify_keys),
            validation=config["dev"],primary="mandatory common final versus frozen and matched trained arm",
            checkpoints=[dict(name=i[0]["name"],age=i[1],sha256=i[3]) for i in latest],
            independent_sealed_at=stamp()))
    with ProcessPoolExecutor(workers) as pool:
        dev=list(pool.map(score,[(*i,events,config["dev"],earth) for i in training]))
        save(out/"validation.json",dev)
        independent=list(pool.map(score,[(*i,verify_events,verify_keys,earth) for i in [*latest,*frozen]]))
    save(out/"independent.json",independent)
    prior={r["name"]:r for r in independent}
    comparison=[]
    references=[r for r in independent if r["variant"]=="frozen"]
    fastest=max(references,key=lambda r:fmean(x["metres"] for x in r["rows"])) if earth else prior[SWITCH_PARENT]
    for r in independent:
        if r["age"] is None:
            continue
        ref=fastest if earth else prior[SWITCH_PARENT]
        if r["variant"]=="gated":
            a=[x["trace"] for x in r["rows"] if x["event"]=="earth"]
            b=[x["trace"] for x in ref["rows"] if x["event"]=="earth"]
            assert a==b,r["name"]
        control=prior[f'{r["seed"]}-{"baseline" if earth else "ungated"}']
        comparators=[ref] if r["name"]==control["name"] else [ref,control]
        for opp in comparators:
            for event in verify_events:
                result=paired(r["rows"],opp["rows"],event)
                comparison.append(dict(name=r["name"],against=opp["name"],**result))
    save(out/"pairs.json",comparison)
    data=[*metrics(dev,"validation"),*metrics(independent,"independent")]
    write_csv(out/"summary.csv",data)
    save(out/"complete.json",dict(seconds=monotonic()-begin,curves_commands=sum(m["commands"] for m in data
        if m["split"]=="validation"),verification_commands=sum(m["commands"] for m in data
        if m["split"]=="independent"),strongest=fastest["name"],finished=stamp()))
    print(stamp(),kind,"protected correction evaluation complete",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=("earth","switch","launch"))
    ap.add_argument("--workers",type=int,default=3)
    a=ap.parse_args()
    run(a.kind,a.workers)
