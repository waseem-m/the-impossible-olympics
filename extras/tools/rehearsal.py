"""Exercise the complete statistical pipeline on two ordinary practice starts.

The check does not open a comparison lock or a results bank, export a classroom
roster, create a lock, start learning or consume measurement IDs.
"""
import argparse
from pathlib import Path
from unittest.mock import patch
import compare
import findings
from field_film import POOL
from practice import save
from survey import evaluate
from probe import group


def test_choices():
    cat=dict(race="sprint/pace/768",teach="adaptive1/jump/1280",
             negative={"noHeight":"matchedcat/range0/1280"})
    walk=dict(race="timing/margin/640",teach="adapt/low/128",
              negative={"old":"Walker"})
    physics=dict(all=dict(common="physics6/moon/896",flat="physics4/earth/1408"),
          special=dict(leg="physics4/leg/384",moon="physics5/moon/640",
                       ice="physics4/ice/896",mix="physics6/steady/768"))
    runners=dict(stride=["Stride","No changes","physics","Walker"],
                 all=["All","Shared","physics",physics["all"]["common"]],
                 flat=["More","Flat","physics",physics["all"]["flat"]])
    events={"pool":[],"earth":["stride","flat","all"]}
    for task,baseline,choice in (("cat","Jolt",cat),("walk","Walker",walk)):
        events[task]=[]
        for name,src in (("base",baseline),("teach",choice["teach"]),("race",choice["race"])):
            runners[task+name]=[task+name,name,task,src]
            events[task].append(task+name)
    for ev,src in physics["special"].items():
        runners[ev]=[ev,"expert","physics",src]
        events[ev]=["stride","all",ev]
    for who,tag,src in POOL:
        events["pool"].append(who)
        runners[who]=[who,tag,"pool",src]
    return dict(cat=cat,walk=walk,physics=physics,broadcast=dict(
        runners=runners,events=events,lab=dict(cat="catteach",walk="walkteach")))


def rehearse(out,workers,choices=None):
    keys=[90111,90112]
    config=test_choices() if choices is None else compare.read(choices)
    fields,checks=compare.tables(config)
    lineup=compare.roster(config)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"practice.json",dict(keys=keys,choices=config,roster=lineup))
    for name,table in fields.items():
        evaluate(table,keys,out/name,workers)
        print("Checked",name,flush=True)
    for name,table in checks.items():
        bar=int(name[3:])
        group(table,keys,out/name,workers=workers,fast=bar!=1,complete=True,gate=bar-1)
        print("Checked",name,flush=True)
    # Exercise the complete file and lineage audit on these rehearsal
    # tables. Keep both the manifest and its hashes inside this folder.
    policies={}
    for items in (*fields.values(),*checks.values()):
        for label,task,name,*_ in items:
            path,cfg=compare.spec(task,name)
            policies[task+"/"+name]=dict(file=str(path.relative_to(compare.ROOT)),weights=compare.sha(path),cfg=cfg)
    rehearsal=dict(fields=fields,probes=checks,policies=policies,keys=keys)
    plan=out/"rehearsal.json"
    save(plan,rehearsal)
    for name in (*fields,*checks):
        d=out/name
        save(d/"checked.json",dict(lock=compare.sha(plan),hashes={f.name:compare.sha(f) for f in sorted(d.iterdir()) if f.is_file()}))
    with patch.object(compare,"LOCK",plan),patch.object(compare,"KEYS",keys):
        compare.assess(compare.read(plan),out)
        compare.assess(compare.read(plan),out)
    with patch.object(findings,"KEYS",keys):
        findings.summary(out,out/"stats")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--choices",type=Path)
    args=p.parse_args()
    rehearse(args.out,args.j,args.choices)
