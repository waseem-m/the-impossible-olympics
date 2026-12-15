"""Compare candidates once on another development block before sealing the lineup."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
from practice import OUT,ROOT,save,sha
from measure import export
from findings import response,rows
from probe import group
from survey import evaluate
from running import EVENTS

KEYS=list(range(92301,92349))
PLAN=ROOT/"design"/"shortlist.json"
DEST=OUT/"selection"/"shortlist"


def inputs(c):
    race=[]
    probes=[]
    for task in ("cat","walk"):
        for s in c[task]["race"]:
            race.append([s,task,s,[task],["high"]])
        for s in c[task]["teach"]:
            probes.append([s,task,s])
    lookup=defaultdict(list)
    for event,names in c["physics"].items():
        for s in names:
            for w in EVENTS if event=="common" else [event]:
                if w not in lookup[s]:
                    lookup[s].append(w)
    race.extend([[s,"physics",s,ev] for s,ev in lookup.items()])
    return race,probes


def decisions(c,tracks,examples,keys=KEYS):
    board=[]
    for task in ("cat","walk"):
        for s in c[task]["race"]:
            g=[r for r in tracks if r["task"]==task and r["source"]==s and r["level"]=="high"]
            assert sorted(int(r["key"]) for r in g)==keys
            vals={k:mean(float(r[k]) for r in g) for k in ("jumps","clean","finish","metres","hits","all_jumps")}
            score=tuple(vals[k] for k in ("jumps","clean","finish","metres"))
            board.append(dict(task=task,role="race",source=s,n=len(g),**vals,order=score))
        for s in c[task]["teach"]:
            g=[r for r in examples if r["task"]==task and r["source"]==s]
            assert sorted(int(r["key"]) for r in g)==keys
            trial=sum(r["all_cross"] and r["one_cm_up"] and r["all_jumps"] for r in g)
            benefit=sum(r["actual40"]-r["under40"] for r in g)
            inc=mean(r["marker40"]-r["marker12"] for r in g)
            eligible=int(benefit>0 and inc>0.)
            both=sum(r["one_cm_up"] for r in g)
            correct={k:sum(r[k] for r in g) for k in ("actual12","actual26","actual40","under40")}
            score=(eligible,trial,sum(correct.values())-correct["under40"],benefit,both)
            board.append(dict(task=task,role="teach",source=s,n=len(g),eligible=eligible,demos=trial,
                       gap_cm=inc,rising=both,help=benefit,**correct,order=score))
    for event,names in c["physics"].items():
        for s in names:
            events=EVENTS if event=="common" else [event]
            g=[r for r in tracks if r["task"]=="physics" and r["source"]==s and r["event"] in events]
            assert sorted((r["event"],int(r["key"])) for r in g)==sorted((e,k) for e in events for k in keys)
            vals={k:mean(float(r[k]) for r in g) for k in ("finish","metres","goal")}
            board.append(dict(task="physics",role=event,source=s,n=len(g),**vals,order=tuple(vals.values())))
    selected={"physics":{},"cat":{},"walk":{}}
    for task in selected:
        for role in dict.fromkeys(a["role"] for a in board if a["task"]==task):
            options=[r for r in board if r["task"]==task and r["role"]==role]
            ranked=sorted(options,key=lambda r:r["order"],reverse=True)
            selected[task][role]=ranked[0]["source"]
            for rank,r in enumerate(ranked,1):
                r["place"]=rank
    return board,selected


def report(c,out):
    tracks=rows(out/"track/starts.csv")
    examples=list(response(out))
    ranked,selection=decisions(c,tracks,examples)
    for k,v in selection.items():
        print(k,v)
    export(out/"rank.csv",ranked)
    save(out/"lineup.json",dict(roles=selection,keys=KEYS,plan=c,hashes={
        k:sha(out/k) for k in ("track/starts.csv","track/bars.csv","cue1/branches.csv",
                              "cue1/paired.csv","rank.csv")}))


def select(file,out,workers):
    c=json.loads(file.read_text())
    for k,d in c.items():
        for group_name,ll in d.items():
            assert len(ll)==len(set(ll))>0,(k,group_name)
    a,b=inputs(c)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"candidate_plan.json",dict(sources=c,keys=KEYS,shortlist=sha(file)))
    evaluate(a,KEYS,out/"track",workers)
    group(b,KEYS,out/"cue1",workers=workers,complete=True)
    report(c,out)


def audit(file,out):
    c=json.loads(file.read_text())
    plan=json.loads((out/"candidate_plan.json").read_text())
    card=json.loads((out/"lineup.json").read_text())
    assert c==card["plan"]==plan["sources"] and sha(file)==plan["shortlist"]
    assert card["keys"]==plan["keys"]==KEYS
    for k,h in card["hashes"].items():
        assert sha(out/k)==h,k
    board,selection=decisions(c,rows(out/"track/starts.csv"),list(response(out)))
    assert selection==card["roles"]
    saved=rows(out/"rank.csv")
    assert saved==[{k:str(r.get(k,"")) for k in saved[0]} for r in board]
    print("Verified",len(board),"ranked entries")
    return selection


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("run","audit"))
    p.add_argument("--plan",type=Path,default=PLAN)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("-j",type=int,default=8)
    a=p.parse_args()
    if a.command=="run":
        select(a.plan,a.out,a.j)
    audit(a.plan,a.out)

