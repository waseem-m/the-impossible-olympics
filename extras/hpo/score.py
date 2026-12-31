"""Deterministic, paired evaluation on campaign-only starts."""
import argparse
from pathlib import Path
from statistics import fmean
from time import monotonic

import numpy as np
import torch

from athlete_audit.benchmark import ROOT, contestant, geometry_hash, reader
from clinic import visitors
from hpo.design import PANEL
from hpo.fit import normalized_obs
from overnight.academy_access import AcademyTrack
from overnight.control import TimingLane, SWITCH_EVENTS
from overnight.hurdle_stress import plan as stress_layout
from overnight.stress import measure as stress_run
from refinement.evaluation import earth_trial
from refinement.residual import trial
from tier1.common import read, save, sha
from tier1.obstacles import Track, card, ordinary, PANEL as COURSES

NATIVE_RUN = dict(schema="tier1",view="",body="biped",recipe={})


def controller(path, activation):
    # Recovery/snapshot is a trusted artifact created by this campaign.
    obj=torch.load(path,weights_only=False,map_location="cpu")
    weights=obj["policy"]
    layers=[(weights[k+".weight"],weights[k+".bias"]) for k in
            ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")]
    with torch.no_grad():
        def predict(obs):
            x=torch.from_numpy(normalized_obs(obs,obj["moments"]).astype("f",copy=False))[None]
            for i,(w,b) in enumerate(layers):
                x=torch.nn.functional.linear(x,w,b)
                if i<2:
                    x=x.tanh() if activation=="tanh" else x.relu()
            return x[0].clamp(-1,1).numpy()
    return predict


def hurdle_race(act, record, key, panel):
    track = AcademyTrack() if record["view"]=="academy" else Track("biped",card("spring")["cfg"])
    plan = ordinary("biped",key,panel) if panel in COURSES else stress_layout(key,panel)
    track.begin(key,plan)
    e=track.e
    physical=geometry_hash(e)
    sense,sensor=reader(record,e,12,running=False)
    while not e.stop:
        cmd=act(sense())
        if isinstance(track,AcademyTrack):
            track.advance(cmd)
        else:
            visitors.move(e,sensor,cmd)
    r=track.verdict()
    reason="legal" if r["legal"] else "contact" if r["hit"] else "fall" if r["fall"] else r["reason"]
    if reason=="fall" and any(b["land"]>=0 and 0<=r["stop"]-b["land"]<=100 for b in track.detail):
        reason="landing_fall"
    return dict(**r,case=panel,key=key,physics=physical,failure=reason)


def evaluate(family, cfg, parent, weights, split):
    torch.set_num_threads(1)
    keys=PANEL[split]
    frozen=weights is None
    act=contestant(parent) if frozen else controller(weights,cfg["activation"])
    if family in ("running","switch"):
        if split=="stress":
            patch="uniform" if family=="switch" and not frozen else "frozen"
            record=parent if frozen or family=="switch" else NATIVE_RUN
            return [dict(measurement,case=f"{law}-{level}-{onset}",key=k,metres=measurement["metres"],
                         survive=measurement["survived"],physics=measurement["start"])
                    for k in keys for law in (1,2,3) for level in ("mild","hard") for onset in (2.,10.5)
                    for measurement in [stress_run(record,act,k,onset,law,level,patch)]]
        rows=[]
        for event in SWITCH_EVENTS:
            for key in keys:
                if family=="switch" and not frozen:
                    r=trial(parent,"Switch",key,event,act,"uniform",factory=TimingLane)
                else:
                    r=earth_trial(act,parent if frozen else NATIVE_RUN,key,event)
                rows.append(dict(r,case=event))
        return rows
    record=parent if frozen or family=="wide" else dict(schema="standard",view="academy",body="biped",recipe={})
    panels=COURSES if split!="stress" else ("jitter","compress")
    return [hurdle_race(act,record,k,p) for p in panels for k in keys]


def worker(request, out):
    job=read(request)
    if job["split"] in ("independent","stress"):
        seal=read(Path(job["seal"]))
        assert any(row=={k:job[k] for k in ("family","cfg","parent","weights","sha")} for row in seal["participants"])
    file=Path(job["weights"]) if job["weights"] else ROOT/job["parent"]["path"]
    assert sha(file)==job["sha"]
    start=monotonic()
    rows=evaluate(job["family"],job["cfg"],job["parent"],Path(job["weights"]) if job["weights"] else None,
                  job["split"])
    save(out,dict(rows=rows,commands=sum(r["commands"] for r in rows),seconds=monotonic()-start,
                  weights=job["sha"],split=job["split"]))


def paired(candidate, default):
    left={(r["key"],r["case"]):r for r in candidate}
    right={(r["key"],r["case"]):r for r in default}
    assert len(left)==len(candidate)==len(default)==len(right) and left.keys()==right.keys()
    pairs=[(left[k],right[k]) for k in sorted(left)]
    assert all(a["start"]==b["start"] and a["physics"]==b["physics"] for a,b in pairs)
    return pairs


def comparison(family, candidate, default):
    pairs=paired(candidate,default)
    run=family in ("running","switch")
    score="metres" if run else "legal"
    cases={}
    for a,b in pairs:
        cases.setdefault(a["case"],[]).append((a,b))
    main=[(a,b) for a,b in pairs if a["case"]!="earth"]
    v=fmean(a[score] for a,b in main)
    ref=fmean(b[score] for a,b in main)
    change=(v-ref)/(max(1e-6,abs(ref)) if run else 1.)
    finish="survive" if run else "legal"
    finish_diff={c:fmean(a[finish]-b[finish] for a,b in p) for c,p in cases.items()}
    primary_ok=change>=(.05 if run else .04)
    joint=[(a,b) for a,b in main if a[finish] and b[finish]]
    speed=0.
    if run:
        earth=cases.get("earth")
        retain=not earth or fmean(a["metres"] for a,b in earth)>=.95*fmean(b["metres"] for a,b in earth)
        safe=retain and all(x>=-.05 for k,x in finish_diff.items() if k!="earth")
    else:
        safe=change>=-.03 and finish_diff.get("both",0.)>=-.03
        if len(joint)>=12:
            speed=1-fmean(a["time"] for a,b in joint)/fmean(b["time"] for a,b in joint)
    return dict(score=v,reference=ref,gain=change,finish_diff=finish_diff,safe=safe,
                joint=len(joint),speed=speed,passes=safe and (primary_ok or speed>=.03))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("request",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    worker(a.request,a.out)
