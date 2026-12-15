"""Assign the 20-second broadcast without consulting a filmed outcome."""
from __future__ import annotations

import argparse
from statistics import mean

from compare import CHOICES, LOCK, roster, read, tables
from field_film import POOL
from findings import rows
from measure import spec
from practice import OUT, sha, save
from tools.shortlist import PLAN, DEST, audit

NEGATIVE = dict(cat="matchedcat/range0/1280", walk="timing/fixed/1536")
TRACK = dict(cat=("Blitz","Blitz","Gauge","Vault"), walk=("Walker","Stride","Leap","Spring"))
WORLDS = dict(moon="Orbit",ice="Glide",leg="Relay",mix="Flux")


def swim():
    folder = OUT/"selection/pool"
    manifest = read(folder/"plan.json")
    data = rows(folder/"starts.csv")
    assert manifest["keys"] == list(range(91001,91025))
    assert sha(folder/"starts.csv") == read(folder/"done.json")["starts"]
    scores = {}
    for i in range(5):
        label = f"lane{i}"
        subset = [r for r in data if r["label"] == label]
        assert sorted(int(r["key"]) for r in subset) == manifest["keys"]
        source, = {r["source"] for r in subset}
        assert sha(spec("pool",source)[0]) == manifest["files"][source]
        scores[source] = mean(float(r["metres"])-float(r["rms_drift"]) for r in subset)
    assert max(scores, key=scores.get) == POOL[-1][2]
    return scores


def reserve(task, roles, rankings):
    champion = roles["race"]
    first = sha(spec(task,champion)[0])
    # A separate teaching specialist competes in lane two when it has distinct weights.
    ordered = [row for row in rankings if row["task"]==task and row["role"]=="race"]
    ordered.sort(key=lambda row:int(row["place"]))
    assert ordered[0]["source"] == champion
    for candidate in [roles["teach"],*(r["source"] for r in ordered[1:])]:
        if sha(spec(task,candidate)[0]) != first:
            return candidate
    raise ValueError("No distinct alternative in the high-course ranking")


def lineup(selected, rankings):
    physics = selected["physics"]
    assert set(physics) == {"common",*WORLDS}
    add = {"slowSurvivor":"physics9/pace/128", "fastSurvivor":"physics8/open/2048"}
    extra = {k:[v,["leg"]] for k,v in add.items() if v!=physics["leg"]}
    changes = dict(all=dict(common=physics["common"],flat="physics4/earth/1408",
                            plain="physics4/plain/1408"),
                   special={k:physics[k] for k in WORLDS}, extra=extra)
    runners, lab = {}, {}
    events = {"pool":[],"earth":["stride","flat","all"]}
    decisions = dict(physics=changes, broadcast=dict(runners=runners,events=events,lab=lab))
    for task,(original,display,teacher,racer) in TRACK.items():
        role = selected[task]
        second = reserve(task,role,rankings)
        sharing = second!=role["teach"]
        decisions[task] = dict(**role,negative={"range":NEGATIVE[task]},
                               other={"reserve":second} if sharing else {})
        assert spec(task,NEGATIVE[task])[1].get("range_only")
        runners[task+"Base"] = [display,"Flat track",task,original]
        runners[task+"Second"] = [teacher,"High runner-up" if sharing else "Height specialist",task,second]
        runners[task+"Race"] = [racer,"High specialist",task,role["race"]]
        events[task] = [task+"Base",task+"Second",task+"Race"]
        lab[task] = task+("Race" if sharing else "Second")
    runners["stride"] = ["Stride","Flat track","physics","Walker"]
    runners["flat"] = ["Tempo","More Earth","physics",changes["all"]["flat"]]
    runners["all"] = ["Switch","All conditions","physics",physics["common"]]
    for event,display in WORLDS.items():
        runners[event] = [display,"Event specialist","physics",physics[event]]
        events[event] = ["stride","all",event]
    for name,tag,source in POOL:
        runners[name] = [name,tag,"pool",source]
        events["pool"].append(name)
    return decisions


def build():
    selected = audit(PLAN,DEST)
    scores = swim()
    print("Five swimmer selection scores",scores)
    decisions = lineup(selected, rows(DEST/"rank.csv"))
    roster(decisions)
    tables(decisions)
    return decisions


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="Create the initial choices once")
    args=p.parse_args()
    if args.write and (LOCK.exists() or CHOICES.exists()):
        p.error("Choices are already recorded")
    choices=build()
    if args.write:
        save(CHOICES,choices)
    assert read(CHOICES)==choices
    print("All named roles agree with the recorded selection rules.")
