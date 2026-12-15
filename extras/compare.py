"""Freeze a single extension roster and compare on fresh, paired development starts.

Only a complete, recorded training ledger can be sealed. No search code runs here.
"""
from pathlib import Path
import argparse
import json
import shutil
import csv
from collections import Counter
from practice import ROOT,OUT,save,sha
from measure import spec,export
from ledger import cost
from extra_meet import CARDS,CLASSROOM,Ticket,entrant
from running import EVENTS
from survey import evaluate,tests,pool_runs
from probe import group

CHOICES=ROOT/"design"/"choices.json"
LOCK=ROOT/"design"/"lock.json"
KEYS=list(range(94001,94101))
LEVELS=["high","varied","low","tower"]
MOVES=["cat","walk"]
FILES=["practice.py","running.py","aquatics.py","live/actors.py","live/meet.py","live/pilots.py",
       "walk.py","measure.py","survey.py","probe.py","compare.py","ledger.py","approach_states.py","landing_states.py","findings.py",
       "live/models/walker2d.xml","live/models/swimmer.xml","vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml",
       "design/PLAN.md","design/HEIGHT.md","design/HIGH.md","design/SELECTION.md","design/LATER.md",
       "core/arena.py","live/extra_meet.py","tools/shortlist.py","tools/choose.py","design/shortlist.json","design/FINALS.md",
       "endpoints.py","tools/matching.py","design/ENDPOINTS.md","design/ALERT.md","design/FILM.md","design/ALIGNMENT.md",
       "tools/positions.py","design/POSITIONS.md","tools/development.py","design/PROGRESS.md",
       "design/ORDER.md","design/order.json","tools/order_progress.py","design/CLOCK.md","tools/clock.py","design/SERIES.md","design/HORIZON.md","design/BALANCE.md","design/PREVIEW.md","tools/spread.py","design/NOISE.md","tools/at_ground.py","tools/between.py","design/BETWEEN.md","tools/stepsize.py","geometry.py","design/CONTACT.md",
       "design/DISCOUNT.md","design/swim3.json","tools/discount.py",
       "design/POSTURE.md","tools/posture.py",
       "tools/length.py","design/LENGTH.md","design/length.json",
       "tools/spacing.py","design/SPACING.md","design/spacing.json",
       "tools/timing.py","design/TIMED.md","design/timed.json",
       "design/LATE.md","tools/late.py",
       "design/CADENCE.md","design/cadence.json","tools/cadence.py","tools/feet.py",
       "design/ALLOWANCE.md","design/WORK.md","tools/work.py",
       "sweep.py","design/CURVE.md","design/COMPARISON.md","design/RESPONSE.md","design/choices.json"]
DEST=OUT/"comparison"


def read(path):
    return json.loads(path.read_text())


def tables(d):
    fields={"pool":[list(x) for x in pool_runs()]}
    probes={1:[],3:[],5:[]}
    for task in MOVES:
        a=d[task]
        field=[]
        def lane(label,src,levels=LEVELS):
            field.append([label,task,src,[task],levels])
        for baseline in (["Blitz","Atlas","Jolt"] if task=="cat" else ["Walker"]):
            lane(baseline,baseline)
        # Use the high-course finalist for racing and the height-response
        # finalist for the cue intervention. A shared checkpoint is allowed.
        for role in ("race","teach"):
            src=a[role]
            lane(role,src)
            for suffix,reading in (("Fixed","fixed"),("LowCue","low"),("Tall","tall")):
                lane(role+suffix,reading+"-gauge/"+src,["high","varied"])
            for number in probes:
                probes[number].append([role,task,src])
        for tag,src in a.get("other",{}).items():
            lane(tag,src,["high","varied"])
        # The two regular-start classroom reels are known examples.
        # Measure each filmed controller on the full first-bar block too.
        film="flying/gauge/384" if task=="cat" else "budget/slope/128"
        probes[1].append(["film",task,film])
        if task=="walk":
            probes[1].append(["mixedFilm",task,"order/walkshuffle1/384"])
            probes[1].append(["timing",task,"reserve/again/384"])
            probes[1].append(["placement",task,"flight/focus/512"])
            for i in (0,1):
                # The inherited actors receive 40 cm on the original
                # channels. Measure their ordinary, varying-height response
                # separately from the two added margin experiments.
                probes[1].append([f"base{i}",task,f"horizon/fast/{256-i*128}"])
                for space in ("room","tight"):
                    probes[1].append([f"{space}{i}",task,f"allowance/{space}{i}/1664"])
        for tag,src in a["negative"].items():
            probes[1].append([tag,task,src])
        from endpoints import order_sources
        for tag,src in order_sources(task):
            probes[1].append([tag,task,src])
        if task=="cat":
            lane("flat0","matchedcat/flat0/1280",["high","varied","low"])
            for k in range(3):
                for kind in ("read","range","blank"):
                    src="adaptive1/jump/1280" if k==0 and kind=="read" else f"matchedcat/{kind}{k}/1280"
                    lane(kind+str(k),src,["high","varied","low"])
                for kind in ("read","range","ordinary"):
                    src=f"catfinal/{kind}{k}/768"
                    lane("later"+kind+str(k),src,["high","varied"])
        fields[task]=field
    phys=[["Walker","physics","Walker"]]
    for tag,src in d["physics"]["all"].items():
        phys.append([tag,"physics",src])
    for event in EVENTS[1:]:
        src=d["physics"]["special"][event]
        phys.append(["special","physics",src,[event]])
        phys.append([event+"OnEarth","physics",src,["earth"]])
        if spec("physics",src)[1].get("alert"):
            phys.append(["silent","physics","no-alert/"+src,[event]])
    for tag,src in d["physics"].get("extra",{}).items():
        phys.append([tag,"physics",*src])
    fields["physics"]=phys
    from endpoints import add_fields
    add_fields(fields)
    return fields,{f"cue{k}":v for k,v in probes.items()}


def roster(d):
    # ID, short broadcast name, description, task and policy.
    sel=d["broadcast"]
    policies={}
    for key,(name,tag,task,src) in sel["runners"].items():
        row=entrant(name,tag,task,src)
        row["file"]=row["sha256"]+".pt"
        policies[key]=row
    assert set(sel["events"])==set(CARDS)
    for ev,labels in sel["events"].items():
        assert len(labels)==3 and len(set(labels))==3
        assert all(policies[label]["cfg"]["task"]==Ticket(ev).task for label in labels)
        assert len(set(policies[label]["sha256"] for label in labels))==3
        if ev in MOVES:
            assert policies[labels[-1]]["source"]==d[ev]["race"]
            assert policies[sel["lab"][ev]]["source"]==d[ev]["teach"]
        if ev in EVENTS[1:]:
            assert policies[labels[-1]]["source"]==d["physics"]["special"][ev]
    return dict(events=sel["events"],lab=sel["lab"],runners=policies)


def document():
    d=read(CHOICES)
    fields,checks=tables(d)
    cast=roster(d)
    all_cases=[j for v in fields.values() for e in v for j in tests(e)]
    labels=[(task,key,event,level) for key,task,src,event,level in all_cases]
    assert len(set(labels))==len(labels)
    pairs={(task,src) for _,task,src,*_ in all_cases}
    pairs.update((task,src) for v in checks.values() for _,task,src in v)
    assert all((row["cfg"]["task"],row["source"]) in pairs for row in cast["runners"].values())
    policies={}
    for task,src in sorted(pairs):
        f,c=spec(task,src)
        policies[task+"/"+src]=dict(file=str(f.relative_to(ROOT)),weights=sha(f),cfg=c)
    return dict(keys=KEYS,seconds=20,fields=fields,probes=checks,policies=policies,roster=cast,
        code={f:sha(ROOT/f) for f in FILES},
        band_files={k:sha(OUT/k/"bands.json") for k in read(ROOT/"design/order.json")},
        ledger=read(OUT/"ledger"/"training.json"),course_runs=len(all_cases)*len(KEYS),
        branch_runs=sum(len(rows)*(10 if name=="cue1" else 5) for name,rows in checks.items())*len(KEYS))


def seal():
    if LOCK.exists() or DEST.exists():
        raise FileExistsError("This comparison is already frozen")
    doc=document()
    save(LOCK,doc)
    print(LOCK,sha(LOCK),doc["course_runs"],"course starts and",doc["branch_runs"],"branches")


def verify():
    doc=read(LOCK)
    assert doc==document(),"The frozen protocol, policies or measurements have changed"
    assert sha(OUT/"ledger"/"cost.csv")==doc["ledger"]["csv"]
    return doc


def deliver(doc):
    CLASSROOM.mkdir(parents=True,exist_ok=False)
    current=doc["roster"]
    for row in current["runners"].values():
        output=CLASSROOM/row["file"]
        if not output.exists():
            shutil.copyfile(spec(row["cfg"]["task"],row["source"])[0],output)
        assert sha(output)==row["sha256"]
    save(CLASSROOM/"roster.json",current)
    print("Live roster matches",sha(LOCK))


def evaluate_set(doc,names,workers,out):
    if not names:
        names=[*doc["fields"],*doc["probes"]]
    for name in names:
        dest=out/name
        if name in doc["fields"]:
            evaluate(doc["fields"][name],doc["keys"],dest,workers,full=True,seconds=20)
        elif name in doc["probes"]:
            bar=int(name[3:])
            group(doc["probes"][name],doc["keys"],dest,workers=workers,complete=True,fast=bar!=1,gate=bar-1)
        else:
            raise ValueError("No such event")
        verify()
        save(dest/"checked.json",dict(lock=sha(LOCK),hashes={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()}))
        print("Finished",name,flush=True)


def ancestry(policies):
    """Track inference variants back to the actual saved policy, including false readings."""
    for key,info in policies.items():
        task,src=key.split("/",1)
        file=ROOT/info["file"]
        # Recorded filenames are canonical even if the condition's name
        # has an extra prefix such as low-gauge/ or no-alert/.
        checkpoint=str(file.relative_to(OUT).with_suffix("")) if file.is_relative_to(OUT) else src
        actual=spec(task,checkpoint)[0]
        assert actual==file and actual==spec(task,src)[0] and sha(file)==info["weights"]
        yield dict(task=task,condition=src,**cost(checkpoint))


def assess(doc,folder):
    for name in (*doc["fields"],*doc["probes"]):
        child=folder/name
        obj=read(child/"checked.json")
        assert obj["lock"]==sha(LOCK)
        assert obj["hashes"]=={f.name:sha(f) for f in child.iterdir() if f.name!="checked.json"}
        info=read(child/"plan.json")
        assert info["keys"]==KEYS
        if name in doc["fields"]:
            assert info["entries"]==doc["fields"][name] and info["full"] and info["seconds"]==20
            with (child/"starts.csv").open() as fh:
                counts=Counter((r["label"],r["event"],r["level"],int(r["key"])) for r in csv.DictReader(fh))
            expect=Counter((label,event,level or "",k) for line in info["entries"]
                           for label,t,s,event,level in tests(line) for k in KEYS)
            assert counts==expect and set(counts.values())=={1}
            if name in MOVES:
                with (child/"bars.csv").open() as fh:
                    bars=Counter((r["label"],r["event"],r["level"],int(r["key"]),int(r["bar"]))
                                 for r in csv.DictReader(fh))
                assert bars==Counter((*k,j) for k in expect for j in range(1,8))
        else:
            assert info["entries"]==doc["probes"][name] and info["complete"]
            from probe import CONDITIONS
            assert info["gate"]==int(name[3:])-1 and info["fast"]==(name!="cue1")
            chosen={n:(h,c,int(not off)) for n,h,c,off in CONDITIONS if name=="cue1" or n in (
                    "low","high","under","mark12","mark40")}
            with (child/"branches.csv").open() as fh:
                counts=Counter()
                for r in csv.DictReader(fh):
                    assert int(r["number"])==info["gate"]+1 and r["complete"]=="1"
                    assert tuple(int(r[k]) for k in ("height_cm","reading_cm","collision"))==chosen[r["branch"]]
                    counts[r["task"],r["label"],int(r["key"]),r["branch"]]+=1
            expect=Counter((t,tag,k,b) for tag,t,s in info["entries"] for k in KEYS for b in chosen)
            assert counts==expect
            with (child/"paired.csv").open() as fh:
                pairs=Counter((r["task"],r["label"],int(r["key"])) for r in csv.DictReader(fh))
            assert pairs==Counter((t,tag,k) for tag,t,s in info["entries"] for k in KEYS)
    aliases=list(ancestry(doc["policies"]))
    target=folder/"ancestry.csv"
    if target.exists():
        with target.open() as fh:
            actual=list(csv.DictReader(fh))
        assert actual==[{k:str(v) for k,v in row.items()} for row in aliases]
    else:
        export(target,aliases)
    print("Verified all starts, branches, records and roster against",sha(LOCK))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["seal","live","check","run","audit"])
    p.add_argument("names",nargs="*")
    p.add_argument("-j",type=int,default=5)
    p.add_argument("--out",type=Path,default=DEST)
    a=p.parse_args()
    if a.action=="seal":
        seal()
    else:
        doc=verify()
        if a.action=="live":
            deliver(doc)
        elif a.action=="run":
            evaluate_set(doc,a.names,a.j,a.out)
        elif a.action=="audit":
            assess(doc,a.out)
        else:
            print("Verified",sha(LOCK))
