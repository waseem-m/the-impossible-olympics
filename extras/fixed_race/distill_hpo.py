"""Evidence-gated previous-policy KL search. Selection reads development only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapreplace
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
from shutil import disk_usage
import time
import traceback

import numpy as np
import torch

from hpo import design
from hpo.preflight import equal
from refinement.evaluation import records
from tier1.common import read, safe_write, save, sha, stamp
from .adaptive import TRAIN_STOP
from .interventions import fit
from .lengths import PRIMARY, EXTENDED
from .report import metric, paired
from .study import CLOSE, batch, format_job, group_name, safe_resources
from .worker_capacity import Gate, PriorityPool

SEEDS=(208041,208042,208043)
FRESH=(208571,208572,208573,208574,208575,208576)
WIDE="horizon/wide/1536"
MID, BASE, LONG, DEEP=1_572_864,3_145_728,6_291_456,12_582_912
GRID=(0.,.125,.25,.5,1.,2.)
FOLLOWUP="rung-followup-v1"
FRONTIER_GRID=(0.,.0625,.125,.5,1.)
FRONTIER={
    "living-randomized": ("biped-living 74112-randomized",
                          "f994b79c8f4be19669694d3aecb84263b11cb52d4de6f17288e285fddc7956d2",64,1.5),
    "geometry-randomized": ("geometry-pilot-207733-randomized-1572864",
                            "6a2748f1888cf774870aead39eb7458124362e42844aaaa11e2f4bcb26a1b3b2",128,.5),
}
DEV=1744100000
TEST=1754100000


@dataclass(frozen=True)
class Profile:
    key: str
    base: dict
    group: tuple
    ages: tuple


def slot(name):
    return int.from_bytes(sha256(name.encode()).digest()[:4],"big")%100000


def scenarios(stage,name,repeat):
    first=DEV if stage=="dev" else DEV+1000 if stage=="validation" else TEST+slot(name)*300
    specs=(("nominal",12),("ordinary",36),("hard",24)) if stage=="dev" else (
           ("nominal",32),("ordinary",96),("hard",48))
    out=[]
    for tier,n in specs:
        out.extend(dict(key=i,tier=tier,repeats=repeat) for i in range(first,first+n))
        first+=n
    return out


def identity(kl,lr=1.,schedule=None):
    return f"k{kl:.6f}-lr{lr:.2f}"+(f"-decay{schedule[0]}" if schedule else "")


def job(profile,seed,kl,lr=1.,schedule=None):
    b=profile.base
    out=dict(b,seed=int(seed),kl=kl,options=["self-distill"] if kl else [],cfg=dict(b["cfg"],lr_mult=lr))
    if schedule:
        out["kl_decay"]=list(schedule)
    return out


def directory(root,profile,seed,kl,lr=1.,schedule=None):
    return root/"runs"/profile.key/identity(kl,lr,schedule)/str(seed)


def prior_contract(old,seed,kl):
    source=old/"runs"/f'{seed}-{"treatment" if kl else "control"}'
    return source,read(source/"job.json")


def check_packets(left,right):
    a,b=[torch.load(p,weights_only=False,map_location="cpu") for p in (left,right)]
    for key in ("policy","optimizer","torch","random","age","updates"):
        assert equal(a[key],b[key]),key
    for key in ("physics","obs","starts"):
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(a["numpy"][1],b["numpy"][1])
    assert a["numpy"][0]==b["numpy"][0] and a["numpy"][2:]==b["numpy"][2:]


def parity(root,old,profile):
    proof=root/"parity.json"
    if proof.exists():
        return read(proof)
    evidence={}
    for kl in (0.,.5):
        archived,legacy=prior_contract(old,SEEDS[0],kl)
        current=job(profile,SEEDS[0],kl)
        expected=dict(legacy,kl=kl)
        assert current==expected,(current,expected)
        stride=legacy["cfg"]["steps"]*legacy["cfg"]["lanes"]
        sinks={}
        for mode,config in (("legacy",legacy),("generalized",current)):
            d=root/"preflight"/identity(kl)/mode
            if not (d/"job.json").exists():
                save(d/"job.json",config)
            for end in ((stride,2*stride) if mode=="generalized" else (2*stride,)):
                fit(d,end,1e20,d/"pause")
            sinks[mode]=d/f"state-{2*stride}.pt"
        check_packets(sinks["legacy"],sinks["generalized"])
        evidence[str(kl)]=dict(exact=True,archive_job=sha(archived/"job.json"))
    save(proof,evidence)
    return evidence


def resolve(root,old,profile,seed,kl,lr,schedule,age,reuse):
    target=directory(root,profile,seed,kl,lr,schedule)
    if reuse and profile.key=="wide" and seed in SEEDS and kl in (0.,.5) and lr==1. and not schedule:
        archived,legacy=prior_contract(old,seed,kl)
        assert dict(legacy,kl=kl)==job(profile,seed,kl)
        options=[archived]
        extend=old.with_name("prior-policy-kl-extend")/"runs"/archived.name
        if extend.is_dir():
            options.append(extend)
        for path in options:
            if (path/f"policy-{age}.json").is_file():
                return path
        # New depth requires an exact copy of the existing optimizer and RNG.
        for path in reversed(options):
            ages=[int(f.stem.split("-")[-1]) for f in path.glob("state-[0-9]*.json")]
            if not ages:
                continue
            start=max(ages)
            if not (target/"job.json").exists():
                import shutil
                save(target/"job.json",legacy)
                for suffix in (".pt",".json"):
                    source=path/f"state-{start}{suffix}"
                    shutil.copy2(source,target/source.name)
                    assert sha(source)==sha(target/source.name)
            break
    return target


def record(profile,path=None,age=None):
    r=dict(profile.base["parent"])
    if path is None:
        if profile.base.get("initial"):
            initial=profile.base["initial"]
            r.update(weights=initial["path"],checksum=initial["checksum"],
                     activation=profile.base["cfg"]["activation"],residual=True,parent=profile.base["parent"])
        return r
    p=path/f"policy-{age}.pt"
    return dict(r,weights=str(p),checksum=read(p.with_suffix(".json"))["sha"],
                activation=profile.base["cfg"]["activation"],residual=profile.base["family"]=="switch",
                parent=profile.base["parent"])


def receipt_name(label):
    # Logical labels retain their seed:arm form in the sealed analysis.
    return label.replace(":", "--")


def bench(root,benchmark,pool,workers,profile,name,entries,stage,repeat=1):
    result=root/f"{stage}-{repeat}.json"
    if result.exists():
        return read(result)
    card=(PRIMARY if repeat==1 else EXTENDED)[profile.group]
    calibrated=read(benchmark/"primary/calibration.json")[group_name(profile.group)]
    panel=scenarios(stage,name,repeat)
    filenames=[receipt_name(label) for label,_ in entries]
    assert len(filenames)==len(set(filenames))
    jobs=[format_job(root,f"{stage}-{repeat}-raw",profile.group,receipt_name(label),rec,panel,card.line,card.cap,calibrated["easy"])
          for label,rec in entries]
    seal=root/f"seal-{stage}-{repeat}.json"
    if not seal.exists():
        save(seal,dict(at=stamp(),scenarios=panel,checkpoints={label:rec["checksum"] for label,rec in entries}))
    else:
        declared=read(seal)
        assert declared["scenarios"]==panel and declared["checkpoints"]=={label:rec["checksum"] for label,rec in entries}
    batch(root,pool,jobs,workers,CLOSE-120)
    if not all(j[0].exists() for j in jobs):
        return None
    rows={label:read(j[0])["rows"] for (label,_),j in zip(entries,jobs,strict=True)}
    ref=rows["parent"]
    by_case={}
    for key in ("nominal","ordinary","hard"):
        r=[x for x in ref if x["tier"]==key]
        by_case[key]={}
        for label,values in rows.items():
            case=[x for x in values if x["tier"]==key]
            by_case[key][label]=dict(metric(case),parent=paired(case,r))
            if stage=="independent" and (profile.key in FRONTIER or name.startswith(FOLLOWUP)):
                references=[name for name,_ in entries if name!="parent" and ":" not in name and not name.startswith("candidate-")]
                by_case[key][label]["references"]={
                    name:paired(case,[x for x in rows[name] if x["tier"]==key]) for name in references
                }
    compare={}
    for label,r in rows.items():
        if ":" not in label:
            continue
        seed,arm=label.split(":",1)
        control_arm=f"control-{arm.split('-')[-1]}" if arm.startswith(("kl-","tuned-r")) else (
            "control-half" if arm.endswith("-half") else "control")
        control=rows.get(f"{seed}:{control_arm}")
        if control is not None and not arm.startswith("control"):
            compare[label]=paired(r,control)
    payload=dict(at=stamp(),benchmark=repeat,tiers=by_case,matched=compare)
    save(result,payload)
    return payload


def checkpoint(profiles,root,old,block,age,pool,reuse):
    profile=profiles[block["profile"]]
    spawned=[]
    pending=[]
    entries=[]
    plan=getattr(pool,"plan",lambda _:None)
    pause=root/"checkpoint-pause"
    if pause.exists():
        pause.unlink()
    for seed in block["seeds"]:
        for arm,kl,lr,schedule in block["arms"]:
            path=resolve(root,old,profile,seed,kl,lr,schedule,age,reuse)
            if not (path/"job.json").exists():
                save(path/"job.json",job(profile,seed,kl,lr,schedule))
            if not (path/f"policy-{age}.json").exists():
                if block.get("archive_only"):
                    raise FileNotFoundError(f"Archive-only checkpoint missing: {path} at {age}")
                if block.get("minimum_resume"):
                    from hpo.fit import latest
                    resumed,_=latest(path)
                    if resumed<block["minimum_resume"]:
                        raise ValueError(f"No verified continuation state at {path}: {resumed}")
                pending.append(path)
            entries.append((f"{seed}:{arm}",path))
    plan(len(pending))
    spawned=[pool.submit(fit,path,age,TRAIN_STOP,pause) for path in pending]
    while any(not f.done() for f in spawned):
        plan(sum(not f.done() for f in spawned))
        if not safe_resources(root):
            pause.touch()
        time.sleep(5)
    plan(0)
    for f in spawned:
        f.result()
    if not all((p/f"policy-{age}.json").exists() for _,p in entries):
        return None
    return [(n,record(profile,p,age)) for n,p in entries]+[("parent",record(profile))]


def arm_utility(receipt,arm,seeds):
    """Prefer reliable parents, then pace and hard-case wins. Use development only."""
    if not receipt:
        return None
    labels=[f"{s}:{arm}" for s in seeds]
    ordinary=receipt["tiers"]["ordinary"]
    hard=receipt["tiers"]["hard"]
    nominal=receipt["tiers"]["nominal"]
    if not all(n in ordinary for n in labels):
        return None
    effects=[ordinary[n]["parent"]["finish_change"] for n in labels]
    strength=[hard[n]["parent"]["finish_change"] for n in labels]
    pace=[ordinary[n]["parent"]["pace_change"] or 0. for n in labels]
    drops=[nominal[n]["parent"]["finish_change"] for n in labels]
    if median(effects)<-.08 or median(drops)<-.09:
        return None
    return float(median(effects)+.45*median(strength)+.08*median(pace))


def block(name,p,arms,ages,seeds=SEEDS,confirm=False):
    return dict(name=name,profile=p,arms=arms,ages=ages,seeds=seeds,confirm=confirm)


def frontier_sample(receipt,label):
    ordinary=receipt["tiers"]["ordinary"]
    compare=ordinary[label]["parent"]
    pace=ordinary["parent"]["pace"]
    if compare["joint"]<20 or not pace:
        return None
    return compare["finish_change"],compare["pace_change"]/pace


def frontier_history(root,finished,profile):
    """Return paired development effects by arm and age on both race lengths."""
    history={}
    for b in finished.values():
        if b["profile"]!=profile or b["confirm"]:
            continue
        for age in b["ages"]:
            folder=root/"blocks"/b["name"]/str(age)
            paths=[folder/f"dev-{scale}.json" for scale in (1,2)]
            if not all(p.exists() for p in paths):
                continue
            panels=[read(p) for p in paths]
            for arm,kl,lr,schedule in b["arms"]:
                if not kl:
                    continue
                effects=[[frontier_sample(p,f"{seed}:{arm}") for p in panels] for seed in b["seeds"]]
                complete=[e for e in effects if all(v is not None for v in e)]
                if len(complete)<2:
                    continue
                med=tuple(tuple(median(e[i][j] for e in complete) for j in (0,1)) for i in (0,1))
                viable=all(f>=-.05 and s>=-.03 for f,s in med)
                score=sum(f+s for f,s in med)
                votes=sum(all(f>=-.05 and s>=-.03 for f,s in e) and
                          any(f>0 or s>.01 for f,s in e) for e in complete)
                history[kl,lr,age]=(viable,score,votes,med)
    return history


def frontier_choices(root,finished,profiles):
    eligible=[]
    def add(priority,b):
        if b["name"] not in finished:
            eligible.append((priority,b))
    def paired_block(key,tag,kl,rate,ages,seeds=SEEDS,confirm=False):
        return block(f"{key}-{tag}",key,[("control",0.,rate,None),(identity(kl,rate),kl,rate,None)],
                     ages,seeds,confirm)
    for index,(key,(_,_,_,alternate)) in enumerate(FRONTIER.items()):
        if key not in profiles:
            continue
        grid=f"{key}-frontier-grid"
        if grid not in finished:
            add(30-index,block(grid,key,[("control",0.,1.,None)]+
                               [(identity(k),k,1.,None) for k in FRONTIER_GRID[1:]],(MID,BASE)))
            continue
        history=frontier_history(root,finished,key)
        baseline=[(v[1],k) for (k,rate,age),v in history.items() if rate==1. and age==BASE]
        best=max([v for v,_ in baseline],default=None)
        trial=.125 if best is None or sum(best-v<.01 for v,_ in baseline)>1 else max(baseline)[1]
        add(20-index,paired_block(key,"frontier-rate-first",trial,alternate,(MID,BASE)))
        for (kl,rate,age),(viable,score,votes,med) in sorted(history.items()):
            if age<BASE or not viable:
                continue
            previous=history.get((kl,rate,age//2))
            trending=previous is not None and score-previous[1]>=.02
            reversal=previous is not None and previous[0]!=viable
            meaningful=any(f>=.025 or s>=.015 for f,s in med)
            if meaningful and votes>=2:
                add(8+min(score,1.),paired_block(key,"frontier-confirm",kl,rate,(age,),FRESH,True))
            if age in (BASE,LONG) and (meaningful or trending or reversal):
                end=age*2
                add(7+min(score,1.),paired_block(key,f"frontier-depth-{identity(kl,rate)}-{end}",kl,rate,(end,)))
        if f"{key}-frontier-rate-first" in finished:
            changed=any(rate==alternate and age==BASE and v[0] and
                        ((k,1.,BASE) not in history or abs(v[1]-history[k,1.,BASE][1])>=.02)
                        for (k,rate,age),v in history.items())
            learning=any(age==BASE and v[0] and (k,rate,MID) in history and
                         v[1]-history[k,rate,MID][1]>=.02 for (k,rate,age),v in history.items())
            if changed or learning:
                other=.5 if alternate>1. else 1.5
                add(5.5,paired_block(key,"frontier-rate-other",trial,other,(MID,BASE)))
        if best is not None:
            competitive={k for v,k in baseline if best-v<.035}
            follow=[]
            if any(k==.0625 and best-v<.01 for v,k in baseline):
                follow.append(.03125)
            if competitive.intersection((.125,.5)):
                follow.append(.25)
            if 1. in competitive and history[1.,1.,BASE][0]:
                follow.append(2.)
            two=history.get((2.,1.,BASE))
            if two and two[0] and best-two[1]<.035:
                follow.append(4.)
            for value in follow:
                add(5,paired_block(key,f"frontier-coefficient-{identity(value)}",value,1.,(MID,BASE)))
    return eligible


def followup_blocks():
    wide_decay=(MID,LONG,.25)
    def make(tag,key,coefficients,ages,*,rate=1.,seeds=SEEDS,archive=False,minimum=None,confirm=False):
        arms=[("control",0.,rate,None)]
        for coefficient,schedule in coefficients:
            arms.append((identity(coefficient,rate,schedule),coefficient,rate,schedule))
        return dict(block(f"{FOLLOWUP}-{tag}",key,arms,ages,seeds,confirm),
                    archive_only=archive,minimum_resume=minimum)
    return (
        make("wide-bridge","wide",[(.125,None),(.125,wide_decay)],(MID,BASE,LONG),archive=True),
        make("spring-bridge","spring-running",[(.5,None)],(900_000,1_800_000),archive=True),
        make("living-confirm-depth","living-randomized",[(.5,None)],(LONG+BASE,DEEP),
             rate=.5,seeds=FRESH,minimum=LONG,confirm=True),
        make("geometry-depth","geometry-randomized",[(.0625,None),(1.,None)],(LONG,),minimum=BASE),
        make("living-coefficients","living-randomized",[(.125,None),(1.,None)],(LONG,),minimum=BASE),
    )


def followup_signal(root,b,age,tier="ordinary"):
    out=root/"blocks"/b["name"]/str(age)
    paths=[out/"dev-1.json",out/"dev-2.json"]
    if not all(p.is_file() for p in paths):
        return []
    panels=[read(p)["tiers"][tier] for p in paths]
    previous_name={
        "geometry-randomized":"geometry-randomized-frontier-grid",
        "living-randomized":"living-randomized-frontier-grid",
    }.get(b["profile"],b["name"])
    previous=root/"blocks"/previous_name/str(age//2)
    previous_paths=[previous/f"dev-{scale}.json" for scale in (1,2)]
    earlier=[read(p)["tiers"][tier] for p in previous_paths] if all(p.is_file() for p in previous_paths) else None
    ranked=[]
    for arm,kl,rate,schedule in b["arms"]:
        voters=0
        value=0.
        for seed in b["seeds"]:
            comparable=[]
            reversed_=False
            label=f"{seed}:{arm}"
            for index,panel in enumerate(panels):
                paired_=panel[label]["parent"]
                pace=panel["parent"]["pace"]
                relative=paired_["pace_change"]/pace if pace and paired_["joint"]>=20 else None
                comparable.append((paired_["finish_change"],relative))
                if earlier and label in earlier[index]:
                    before=earlier[index][label]["parent"]["finish_change"]
                    reversed_|=before<-.05 and paired_["finish_change"]-before>=.05
            if all(f>=-.05 and (s is None or s>=-.03) for f,s in comparable) and any(
                    reversed_ or f>=.025 or (s is not None and s>=.015) for f,s in comparable):
                voters+=1
                value+=sum(f+(s or 0.) for f,s in comparable)
        if voters>=2:
            ranked.append((value,(arm,kl,rate,schedule)))
    return sorted(ranked,reverse=True)


def followup_next(root,finished,profiles):
    plans=followup_blocks()
    for b in plans:
        if b["name"] not in finished and b["profile"] in profiles:
            return b
    # Continue the most promising KL arm alongside zero KL. Also allow a
    # promising PPO checkpoint to justify the probe of its paired KL recipe.
    for b in (plans[3],plans[4],plans[0],plans[1]):
        age=b["ages"][-1]
        signals=followup_signal(root,b,age)
        if not signals:
            continue
        selected=next((arm for _,arm in signals if arm[1]),None)
        if selected is None:
            if b["profile"] in ("wide","spring-running"):
                continue
            selected=b["arms"][-1]
        if b["profile"]=="wide":
            dev=read(root/"blocks"/b["name"]/str(age)/"dev-2.json")["tiers"]["ordinary"]
            frontier=max(dev[n]["rate"] for n in (FRONTIER["living-randomized"][0],FRONTIER["geometry-randomized"][0]))
            if max(dev[f"{seed}:{selected[0]}"]["rate"] for seed in b["seeds"])<frontier-.05:
                continue
        if b["profile"]=="spring-running":
            dev=read(root/"blocks"/b["name"]/str(age)/"dev-2.json")["tiers"]["ordinary"]
            frontier=max(dev[n]["rate"] for n in ("parent","Switch","Flux") if n in dev)
            if max(dev[f"{seed}:{selected[0]}"]["rate"] for seed in b["seeds"])<frontier-.05:
                continue
        name=f"{b['name']}-long"
        if name not in finished:
            return dict(b,name=name,ages=(3_600_000 if b["profile"]=="spring-running" else DEEP,),
                        arms=[b["arms"][0],selected],minimum_resume=age,archive_only=False)
    return None


def next_block(root,profiles):
    finished={}
    for info in (root/"blocks").glob("*/decision.json"):
        b=read(info)
        if not (info.parent/"done.json").is_file():
            return b
        finished[b["name"]]=b
    if (root/FOLLOWUP/"registration.json").exists():
        extension=followup_next(root,finished,profiles)
        if extension:
            return extension
    if "wide-grid" not in finished:
        return block("wide-grid","wide",[("control",0.,1.,None)]+
                     [(identity(kl),kl,1.,None) for kl in GRID[1:]],(MID,BASE))
    frontier=frontier_choices(root,finished,profiles)
    priority=[option for option in frontier if option[0]>=19]
    if priority:
        return max(priority,key=lambda option:option[0])[1]
    eligible=[]
    winners={}
    depth_candidates={}
    for b in finished.values():
        if b["confirm"]:
            continue
        for age in b["ages"]:
            receipt=root/"blocks"/b["name"]/str(age)/"dev-1.json"
            if not receipt.is_file():
                continue
            d=read(receipt)
            for arm,kl,lr,schedule in b["arms"]:
                u=arm_utility(d,arm,b["seeds"])
                if kl and u is not None:
                    candidate=(u,b,age,kl,lr,schedule)
                    if b["profile"] not in winners or winners[b["profile"]][0]<u:
                        winners[b["profile"]]=candidate
                    if age>=BASE and (b["profile"] not in depth_candidates or depth_candidates[b["profile"]][0]<u):
                        depth_candidates[b["profile"]]=candidate
    def add(priority,b):
        if b["name"] not in finished:
            eligible.append((priority,b))
    if "wide" in winners:
        u,b,age,k,lr,s=winners["wide"]
        deep=depth_candidates.get("wide")
        if deep and deep[0]>=-.025:
            value,_,at,k_deep,lr_deep,s_deep=deep
            end=LONG if at<LONG else DEEP
            if at<DEEP:
                add(4+value,block(f"wide-depth-{identity(k_deep,lr_deep,s_deep)}-{end}","wide",
                    [("control",0.,lr_deep,None),(identity(k_deep,lr_deep,s_deep),k_deep,lr_deep,s_deep)],(end,)))
        if u>=-.025:
            if u>.015:
                add(8+u,block("wide-confirm","wide",[("control",0.,lr,None),(identity(k,lr,s),k,lr,s)],
                               (max(MID,age),),FRESH,True))
                add(5+u,block(f"wide-rate-{identity(k)}","wide",
                    [("control",0.,1.,None),("control-half",0.,.5,None),
                     ("tuned",k,1.,None),("tuned-half",k,.5,None)],(MID,BASE)))
                if b["name"].startswith("wide-rate-"):
                    rate=.25 if lr<1. else 1.5
                    suffix=f"r{int(rate*100):03d}"
                    add(3.7+u,block(f"wide-rate-{identity(k,rate)}","wide",
                        [(f"control-{suffix}",0.,rate,None),(f"tuned-{suffix}",k,rate,None)],(MID,BASE)))
                add(3.8+u,block(f"wide-decay-{identity(k)}","wide",
                    [("control",0.,1.,None),("constant",k,1.,None),("decay",k,1.,(MID,LONG,.25))],(MID,BASE,LONG)))
                tried={a[1] for p in finished.values() if p["profile"]=="wide" for a in p["arms"]}
                neighbors=sorted(x for x in tried if x>0 and x!=k)
                alternatives=[round((k*n)**.5,6) for n in sorted(neighbors,key=lambda x:abs(np.log(x/k)))[:2]]
                if k==min(x for x in tried if x>0):
                    alternatives.append(k/2)
                if k==max(tried):
                    alternatives.append(k*2)
                for value in alternatives:
                    if .03125<=value<=4. and value not in tried:
                        if (root/FOLLOWUP/"registration.json").exists() and any(
                                .8<value/x<1.25 for x in tried if x>0):
                            continue
                        add(3.5+u,block(f"wide-refine-{identity(value)}","wide",
                                       [("control",0.,1.,None),(identity(value),value,1.,None)],(MID,BASE)))
    # Transfer uses declared compatible parents and frozen validation diagnostics.
    # Prioritize another track while preserving the independent benchmark.
    for key,p in profiles.items():
        if key=="wide" or key in FRONTIER:
            continue
        add((6. if p.group[1]=="running" else 4.6),block(f"{key}-transfer",key,
            [("control",0.,1.,None),(identity(.5),.5,1.,None)],p.ages[:2]))
        if key in winners:
            u,b,age,k,lr,s=winners[key]
            if u>.02:
                add(7+u,block(f"{key}-confirm",key,[("control",0.,lr,None),(identity(k,lr,s),k,lr,s)],
                             (age,),FRESH,True))
                if age<p.ages[-1]:
                    add(4+u,block(f"{key}-extend",key,[("control",0.,lr,None),(identity(k,lr,s),k,lr,s)],(p.ages[-1],)))
                for value in (.25,1.):
                    n=f"{key}-coefficient-{identity(value)}"
                    add(3.6+u,block(n,key,[("control",0.,1.,None),(identity(value),value,1.,None)],p.ages[:2]))
    # Give another qualified parent its initial screen before revisiting any
    # method-level result. This does not preempt already admitted paired blocks.
    unseen=[(priority,b) for priority,b in eligible if b["profile"]!="wide" and b["name"].endswith("-transfer")]
    if unseen:
        eligible=unseen
    else:
        eligible.extend(frontier)
    return max(eligible,default=(0,None),key=lambda x:(x[0],x[1]["name"] if x[1] else ""))[1]


def candidates(root,benchmark,old):
    _,legacy=prior_contract(old,SEEDS[0],.5)
    profiles={"wide":Profile("wide",legacy,("biped","hurdles"),(MID,BASE,LONG))}
    roster=read(benchmark/"registration.json")["roster"]
    source=benchmark/"primary"/"validation"
    screened={}
    for d in sorted(source.glob("*")):
        features=[]
        for p in sorted(d.glob("*.json")):
            if p.stem not in roster:
                continue
            r=roster[p.stem]
            rows=read(p).get("rows",[])
            if not rows:
                continue
            ordinary=metric([x for x in rows if x["tier"]=="ordinary"])
            if ordinary["rate"]<.70:
                continue
            hard_path=benchmark/"primary"/"calibrate"/d.name/p.name
            hard=None
            if hard_path.is_file():
                sample=[x for x in read(hard_path)["rows"] if x["tier"]=="hard"]
                hard=metric(sample)["rate"] if sample else None
            features.append(dict(record=r,ordinary=ordinary,hard=hard))
        features.sort(key=lambda x:(x["ordinary"]["rate"],x["ordinary"]["pace"] or 0),reverse=True)
        screened[d.name]=features
    if not (root/"parent-screen.json").exists():
        save(root/"parent-screen.json",dict(at=stamp(),screened={g:[dict(name=o["record"]["name"],
             checksum=o["record"]["checksum"],ordinary=o["ordinary"],hard=o["hard"]) for o in x]
             for g,x in screened.items()}))
    # Reuse a verified 33-feature residual from the Switch lineage, not a
    # zero-initialized head. Match the teacher's native observation/action space.
    runners=screened.get("biped-running",[])
    for o in runners:
        r=o["record"]
        if (r.get("residual") and r.get("weights") and r.get("parent",{}).get("name")=="Switch"
                and o["ordinary"]["rate"]>=runners[0]["ordinary"]["rate"]-.08):
            seed=SEEDS[0]
            p=dict(family="switch",method="uniform",cfg=design.recipe("switch",activation=r["activation"]),
                   parent=r["parent"],options=[],seed=seed,
                   initial=dict(path=r["weights"],checksum=r["checksum"]),
                   teacher=dict(path=r["weights"],checksum=r["checksum"],packet=True))
            key="switch-residual"
            profiles[key]=Profile(key,p,("biped","running"),(900_000,1_800_000,3_600_000))
            break
    # A separate historical career can transfer if it uses the compatible
    # native 413-feature hurdle view and has measurable hard-course headroom.
    from athlete_audit.benchmark import ROOT
    for o in screened.get("biped-hurdles",[]):
        r=o["record"]
        if r["name"]==WIDE or r.get("weights") or o["hard"] is None or o["ordinary"]["rate"]-o["hard"]<.04:
            continue
        try:
            tensors=torch.load(ROOT/r["path"],weights_only=True,map_location="cpu")
            first=tensors["mlp_extractor.policy_net.0.weight"]
        except (KeyError,ValueError,TypeError):
            continue
        if first.shape[1]!=413 or not r["recipe"].get("task")=="walk":
            continue
        p=dict(legacy,parent=r,teacher=r,cfg=design.recipe("wide",actor=int(first.shape[0]),critic=int(first.shape[0])))
        key="hurdle-"+str(slot(r["name"]))
        profiles[key]=Profile(key,p,("biped","hurdles"),(MID,BASE,LONG))
    return profiles


def capacity(root,b,workers,profile):
    # Count only remaining work. Archived control receipts and completed age
    # packets can shorten a block, while the estimator reserves scoring time.
    end=b["ages"][-1]
    runs=[]
    for seed in b["seeds"]:
        for arm,kl,lr,schedule in b["arms"]:
            d=directory(root,profile,seed,kl,lr,schedule)
            if (d/f"policy-{end}.json").exists():
                continue
            states=[read(p)["age"] for p in d.glob("state-*.json") if p.with_suffix(".pt").is_file()]
            runs.append(max(states,default=0))
    stats=[read(p) for p in (root/"runs"/profile.key).glob("*/*/progress.json")]
    rates=[r["increment"]/r["seconds"] for r in stats if r["increment"] and r["seconds"]>30]
    rate=median(rates) if rates else 1500.
    slots=[0.]*workers
    for age in runs:
        heapreplace(slots,slots[0]+max(0,end-age)/rate)
    horizon=max(slots)
    sample_bytes=max((r["packet_bytes"] for r in stats),default=8*2**20)
    writes=max(512*2**20,sample_bytes*len(runs)*5)
    return (safe_resources(root) and disk_usage(root).free>=design.FLOORS[1]+writes and
            time.time()+1.35*horizon+(2700 if profile.key in FRONTIER else 1800)<TRAIN_STOP)


def transfer_profiles(root,benchmark,pool,workers):
    """Freeze qualifications and exact recovery evidence before transfer training."""
    directory_=root/"transfer-registration"
    roster=read(benchmark/"registration.json")["roster"]
    screened=read(root/"parent-screen.json")["screened"]
    from athlete_audit.benchmark import ROOT
    from .sim import load
    admissions={}
    for key,name,group,interface,width_in in (
            ("spring-running","Spring",("biped","running"),"native_running",413),
            ("cat-copy-hurdles","cat-sd1 75204-copy",("cat","hurdles"),"native_cat_hurdles",73)):
        receipt=directory_/f"{key}.json"
        if not receipt.exists():
            if not safe_resources(root) or time.time()+1800>=TRAIN_STOP:
                continue
            people=screened[group_name(group)]
            candidate=next((r for r in people if r["name"]==name),None)
            if not candidate or candidate["ordinary"]["rate"]<people[0]["ordinary"]["rate"]-.08:
                save(receipt,dict(admitted=False,reason="outside ordinary frontier screen"))
                continue
            parent=next(r for r in roster.values() if r["checksum"]==candidate["checksum"])
            try:
                tensors=torch.load(ROOT/parent["path"],weights_only=True,map_location="cpu")
                first=tensors["mlp_extractor.policy_net.0.weight"]
                assert first.shape[1]==width_in and tensors["action_net.weight"].shape[0]==6
                cfg=design.recipe("wide",actor=int(first.shape[0]),critic=int(first.shape[0]),lanes=6,steps=500,batch=150)
                profile=Profile(key,dict(family="wide",method="native-transfer",parent=parent,teacher=parent,
                                         cfg=cfg,**{interface:True}),group,(900_000,1_800_000,3_600_000))
                anchor=bench(directory_/key,benchmark,pool,workers,profile,key,[("parent",parent)],"dev")
                if anchor is None:
                    continue
                tiers=anchor["tiers"]
                if tiers["ordinary"]["parent"]["rate"]-tiers["hard"]["parent"]["rate"]<.04:
                    save(receipt,dict(admitted=False,reason="no hard-course shortfall",anchor=anchor))
                    continue
                stride=cfg["steps"]*cfg["lanes"]
                # Use a separate preflight seed. Frozen actor actions and exact
                # split-vs-continuous packets are inspected before training admission.
                from .interventions import environment
                spec=job(profile,SEEDS[0]+100,0.5)
                env=environment(spec,0)
                try:
                    obs,_=env.reset()
                    assert obs.shape==(width_in,) and load(parent)(obs).shape==(6,)
                finally:
                    env.close()
                paths=[directory_/key/"preflight"/v for v in ("split","continuous")]
                smoke=root/"transfer-adapter-smoke"/interface
                packet_names=[f"state-{2*stride}.pt"]*2
                existing=[smoke/v/n for v,n in zip(("split","continuous"),packet_names,strict=True)]
                if (smoke/"verified.json").is_file() and all(read(p.parent/"job.json")==spec for p in existing):
                    assert [sha(p) for p in existing]==read(smoke/"verified.json")["checkpoints"]
                    paths=[p.parent for p in existing]
                for path,stops in zip(paths,((stride,2*stride),(2*stride,)),strict=True):
                    if not (path/"job.json").exists():
                        save(path/"job.json",spec)
                    for end in stops:
                        if not (path/f"policy-{end}.json").exists():
                            pool.submit(fit,path,end,TRAIN_STOP,path/"pause").result()
                packets=[path/f"state-{2*stride}.pt" for path in paths]
                check_packets(*packets)
                save(receipt,dict(at=stamp(),admitted=True,profile=vars(profile),anchor=anchor,
                                  proof={str(p.relative_to(root)):sha(p) for p in packets}))
            except Exception:
                save(receipt.with_suffix(".adapter-error.json"),dict(status="implementation-error",reason=traceback.format_exc()),replace=True)
                raise
        decision=read(receipt)
        if decision["admitted"]:
            p=decision["profile"]
            admissions[key]=Profile(**dict(p,group=tuple(p["group"]),ages=tuple(p["ages"])))
    return admissions


def frontier_actor_check(profile):
    from unittest.mock import patch
    from hpo import fit as fitting
    from teacher.relay import raw
    from .interventions import environment
    from .sim import load

    spec=job(profile,SEEDS[0]+200,.125)
    parent=spec["parent"]
    guide=fitting.checkpoint_actor_source(parent)
    with patch.object(fitting,"make_environment",environment):
        model=fitting.create(spec)
    try:
        obs=model.env.reset()
        assert obs.shape==(spec["cfg"]["lanes"],413)
        assert model.action_space.shape==(6,)
        frozen=load(parent)
        with torch.no_grad():
            x=torch.from_numpy(obs)
            np.testing.assert_allclose(model.policy.get_distribution(x).distribution.loc.numpy(),
                                       raw(guide,x).numpy(),rtol=0,atol=2e-6)
            np.testing.assert_array_equal(model.policy.log_std.numpy(),guide["log_std"].numpy())
        actions,_=model.predict(obs,deterministic=True)
        np.testing.assert_allclose(actions,np.stack([frozen(o) for o in obs]),rtol=0,atol=2e-6)
        return [(e.env.key,e.env.space.plan,e.env.space.initial) for e in model.env.envs]
    finally:
        model.env.close()


def frontier_preflight(root,benchmark,workers):
    import cloudpickle

    out=root/"frontier-registration"
    roster=read(benchmark/"registration.json")["roster"]
    benchmark_sha=sha(benchmark/"registration.json")
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        for key,(name,checksum,width,rate) in FRONTIER.items():
            receipt=out/f"{key}.json"
            if receipt.exists():
                continue
            if not safe_resources(root) or time.time()+1800>=TRAIN_STOP:
                break
            try:
                parents=[p for p in roster.values() if p["name"]==name and p["checksum"]==checksum]
                assert len(parents)==1
                parent=parents[0]
                assert parent["body"]=="biped" and parent["recipe"]["task"]=="walk"
                assert parent.get("activation","tanh")=="tanh" and not parent.get("residual")
                cfg=design.recipe("wide",actor=width,critic=width)
                profile=Profile(key,dict(family="wide",method="whole",cfg=cfg,parent=parent,teacher=parent,
                                         randomized=True),("biped","hurdles"),(MID,BASE,LONG,DEEP))
                started=pool.submit(frontier_actor_check,profile).result()
                stride=cfg["lanes"]*cfg["steps"]
                evidence={}
                starts={}
                for kl in (0.,.125):
                    spec=job(profile,SEEDS[0]+200,kl)
                    paths=[out/key/identity(kl)/mode for mode in ("split","continuous")]
                    for path in paths:
                        if not (path/"job.json").exists():
                            save(path/"job.json",spec)
                        assert read(path/"job.json")==spec
                    futures=[pool.submit(fit,path,end,TRAIN_STOP,path/"pause")
                             for path,end in zip(paths,(stride,2*stride),strict=True)]
                    for future in futures:
                        future.result()
                    pool.submit(fit,paths[0],2*stride,TRAIN_STOP,paths[0]/"pause").result()
                    packets=[path/f"state-{2*stride}.pt" for path in paths]
                    check_packets(*packets)
                    first=paths[0]/f"state-{stride}.pt"
                    packet=torch.load(first,weights_only=False,map_location="cpu")
                    lanes=cloudpickle.loads(packet["lanes"])
                    starts[kl]=[(e.env.key,e.env.space.plan,e.env.space.initial) for e in lanes]
                    evidence[str(kl)]=dict(packets={str(p.relative_to(root)):sha(p) for p in packets},
                                          first_rollout=sha(first),starts=starts[kl])
                # Same initialization and exposure draw in both arms. The
                # second rollout may diverge through the policies' actions.
                assert starts[0.]==starts[.125]
                save(receipt,dict(at=stamp(),admitted=True,benchmark_sha=benchmark_sha,profile=vars(profile),
                                  grid=FRONTIER_GRID,bounds=[.03125,4.],alternate=rate,starts=started,
                                  discovery=SEEDS,confirmation=FRESH,proof=evidence))
                print("Qualified",key,flush=True)
            except Exception:
                save(receipt,dict(at=stamp(),admitted=False,benchmark_sha=benchmark_sha,reason=traceback.format_exc()))
                print(key,read(receipt)["reason"],flush=True)


def registered_frontiers(root,benchmark):
    admitted={}
    fingerprint=sha(benchmark/"registration.json")
    for key in FRONTIER:
        path=root/"frontier-registration"/f"{key}.json"
        if path.exists():
            r=read(path)
            assert r["benchmark_sha"]==fingerprint
            if r["admitted"]:
                p=r["profile"]
                admitted[key]=Profile(**dict(p,group=tuple(p["group"]),ages=tuple(p["ages"])))
    return admitted


def named_references(benchmark,profile):
    names={("biped","hurdles"):("Spring","biped-living 74112-randomized","geometry-pilot-207733-randomized-1572864"),
           ("biped","running"):("Spring","Switch","Flux","biped-living 74113-adversarial"),
           ("cat","hurdles"):("cat-sd1 75204-copy","finish/usual/1024","sprint/pace/896")}
    return [(r["name"],r) for r in read(benchmark/"registration.json")["roster"].values()
            if r["name"] in names.get(profile.group,()) and r["checksum"]!=profile.base["parent"]["checksum"]]


def select_individuals(root,benchmark,old,pool,workers,profile,reuse,*,grid_only=False,snapshot=None):
    paths=sorted((root/"blocks").glob("*/decision.json"))
    grids=[read(p) for p in paths if (p.parent/"done.json").exists()]
    is_frontier=profile.key in FRONTIER or snapshot is not None
    grid_name=f"{profile.key}-frontier-grid" if profile.key in FRONTIER else "wide-grid"
    ranks=[]
    for grid in grids:
        if grid["profile"]!=profile.key or grid["confirm"] or (grid_only and grid["name"]!=grid_name):
            continue
        for age in grid["ages"]:
            d=root/"blocks"/grid["name"]/str(age)/"dev-1.json"
            if not d.is_file():
                continue
            tiers=read(d)["tiers"]
            extension=d.with_name("dev-2.json")
            extended=read(extension)["tiers"]["ordinary"] if is_frontier and extension.exists() else None
            if is_frontier and extended is None:
                continue
            for arm,kl,lr,schedule in grid["arms"]:
                if not kl and snapshot is None:
                    continue
                for seed in grid["seeds"]:
                    label=f"{seed}:{arm}"
                    row=tiers["ordinary"][label]
                    pace=row["pace"] or 0.
                    if is_frontier:
                        changes=[r[label]["parent"]["finish_change"] for r in (tiers["ordinary"],extended)]
                        if min(changes)<(-.10 if snapshot else -.05):
                            continue
                    elif row["rate"]<.85 or tiers["nominal"][label]["parent"]["finish_change"]<-.10:
                        continue
                    ranks.append(dict(seed=seed,age=age,kl=kl,lr=lr,schedule=schedule,rate=row["rate"],pace=pace,
                                      hard=tiers["hard"][label]["rate"],
                                      long_rate=extended[label]["rate"] if extended else 0.,
                                      long_pace=(extended[label]["pace"] or 0.) if extended else 0.))
    if not ranks:
        return
    top=[]
    axes=((lambda r:(r["rate"],r["pace"])),(lambda r:(r["long_rate"],r["long_pace"])),
          (lambda r:(r["long_pace"],r["long_rate"]))) if is_frontier else (
          (lambda r:(r["rate"],r["hard"],r["pace"])),(lambda r:(r["pace"],r["rate"],r["hard"])),
          (lambda r:(r["hard"],r["rate"],r["pace"])))
    families=[[r for r in ranks if bool(r["kl"])==kl] for kl in (False,True)] if snapshot else [ranks]
    for family in families:
        for key in axes:
            if family:
                r=max(family,key=key)
                if r not in top:
                    top.append(r)
    stage_name=("wide-fixed" if not is_frontier else f"{profile.key}-first-grid") if grid_only else f"{profile.key}-end-of-campaign"
    target=root/(("fixed-finalists" if not is_frontier else f"finalists-{profile.key}-first-grid")
                 if grid_only else f"finalists-{profile.key}")
    if snapshot:
        stage_name=f"{snapshot}-{profile.key}"
        target=root/f"finalists-{stage_name}"
    entries=[("parent",record(profile))]+named_references(benchmark,profile)
    names=[]
    for i,r in enumerate(top):
        seed,age,k,lr,s=[r[x] for x in ("seed","age","kl","lr","schedule")]
        label=f"candidate-{i}-{seed}-{age}"
        p=resolve(root,old,profile,seed,k,lr,s,age,reuse)
        ctrl=resolve(root,old,profile,seed,0.,lr,None,age,reuse)
        entries.append((label,record(profile,p,age)))
        if k:
            entries.append((label+"-ppo",record(profile,ctrl,age)))
        names.append(label)
    if snapshot:
        freeze=target/"validation-entrants.json"
        if not freeze.exists():
            save(freeze,dict(entries=entries,names=names))
        frozen=read(freeze)
        entries,names=frozen["entries"],frozen["names"]
    selection=target/"selected.json"
    if not selection.exists():
        d=bench(target,benchmark,pool,workers,profile,stage_name,entries,"validation")
        if not d:
            return
        sample=d["tiers"]["ordinary"]
        qualified=[n for n in names if sample[n]["rate"]>=sample["parent"]["rate"]-.08]
        speed_panel=sample
        if is_frontier:
            ext=bench(target,benchmark,pool,workers,profile,stage_name,entries,"validation",2)
            if not ext:
                return
            speed_panel=ext["tiers"]["ordinary"]
            qualified=[n for n in names if sample[n]["parent"]["finish_change"]>=-.05 and
                       speed_panel[n]["parent"]["finish_change"]>=-.05]
        if not qualified:
            save(selection,dict(at=stamp(),entrants=[]))
            return
        chosen={max(qualified,key=lambda n:(sample[n]["rate"],sample[n]["pace"] or 0)),
                max(qualified,key=lambda n:((speed_panel[n]["parent"]["pace_change"] or 0.)
                      if snapshot and speed_panel[n]["parent"]["joint"]>=20 else
                      (-float("inf") if snapshot else speed_panel[n]["pace"] or 0),speed_panel[n]["rate"]))}
        save(selection,dict(at=stamp(),entrants=sorted(chosen)))
    chosen=read(selection)["entrants"]
    if chosen:
        sealed=[(i,r) for i,r in entries if i in chosen or i.removesuffix("-ppo") in chosen or not i.startswith("candidate")]
        for repeat in (1,2):
            bench(target,benchmark,pool,workers,profile,stage_name,sealed,"independent",repeat)


def report(root):
    if not (root/"registration.json").exists():
        return
    lines=["# Self-distillation HPO","",f"Snapshot {stamp()}",""]
    def results(directory_, stage, age=None):
        for scale,label in ((1,"primary"),(2,"extended")):
            f=directory_/f"{stage}-{scale}.json"
            if f.is_file():
                result=read(f)
                lines.append(f"  - {label} | {stage}"+(f" | {age:,} decisions" if age else ""))
                for name,r in result["tiers"]["ordinary"].items():
                    speed=f"{r['pace']:.2f} m/s" if r["pace"] is not None else "no finishers"
                    comparison=r["parent"]
                    outcome=("strict Pareto improvement" if comparison["strict_pair"] else
                             "practical improvement" if comparison["practical_pair"] else "inconclusive or trade-off")
                    lines.append(f"    - {name} | {r['finishes']}/{r['n']} legal finishes | {speed} | "
                                 f"{comparison['joint']} joint finishes | {outcome} vs parent")
    for title,component in (("Archived matched comparison","archive-comparison"),
                            ("Individually selected finalists","fixed-finalists")):
        lines.extend(("",f"## {title}"))
        results(root/component,"independent")
    for path in sorted(root.glob("finalists-*")):
        lines.extend(("", f"## {path.name}"))
        results(path,"independent")
    lines.extend(("", "## Training blocks"))
    for p in sorted((root/"blocks").glob("*/decision.json")):
        b=read(p)
        done=p.parent/"done.json"
        state=read(done)["state"] if done.exists() else "in progress"
        lines.append(f"- {b['name']} | {state} | {len(b['seeds'])} paired seeds")
        for age in b["ages"]:
            results(p.parent/str(age),"independent",age)
            results(p.parent/str(age),"dev",age)
    safe_write(root/"LATEST.md",lambda f:f.write(("\n".join(lines)+"\n").encode()),replace=True)


def main(root,benchmark,old,workers):
    assert benchmark.name=="fixed-distance-v2"
    root.mkdir(parents=True,exist_ok=True)
    profiles=candidates(root,benchmark,old)
    registered=root/"registration.json"
    if not registered.exists():
        save(registered,dict(at=stamp(),benchmark_sha=sha(benchmark/"registration.json"),
                             profiles={key:vars(p) for key,p in profiles.items()}, discovery=SEEDS, confirmation=FRESH,
                             bounds=[.03125,4.],grid=GRID,train_stop=TRAIN_STOP,cutoff=CLOSE))
    else:
        manifest=read(registered)
        assert manifest["benchmark_sha"]==sha(benchmark/"registration.json")
        profiles={key:Profile(**dict(p,group=tuple(p["group"]),ages=tuple(p["ages"])))
                  for key,p in manifest["profiles"].items()}
    extension=root/FOLLOWUP/"registration.json"
    if not extension.exists():
        save(extension,dict(at=stamp(),benchmark_sha=sha(benchmark/"registration.json"),
                            blocks=followup_blocks(),parent_registration=sha(registered),
                            train_stop=TRAIN_STOP,close=CLOSE))
    assert read(extension)["benchmark_sha"]==sha(benchmark/"registration.json")
    try:
        parity(root,old,profiles["wide"])
        reuse=True
    except (AssertionError,ValueError,FileNotFoundError):
        save(root/"archive-reuse-failed.json",dict(error=traceback.format_exc(),at=stamp()),replace=True)
        reuse=False
    control=os.environ.get("OLYMPICS_CAPACITY_DIR")
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as executor:
        pool=PriorityPool(executor,Gate(control),workers) if control else executor
        plan=getattr(pool,"plan",lambda _:None)
        if control:
            pool.gate.begin()
        qualified=False
        while time.time()<TRAIN_STOP:
            if not qualified and (root/"blocks/wide-grid/done.json").exists():
                profiles.update(transfer_profiles(root,benchmark,pool,min(workers,4)))
                plan(0)
                qualified=True
            profiles.update(registered_frontiers(root,benchmark))
            b=next_block(root,profiles)
            if not b:
                break
            path=root/"blocks"/b["name"]
            refresh=b["name"]==f"{FOLLOWUP}-living-confirm-depth"
            if refresh and not (root/FOLLOWUP/"archive-review.json").exists() and safe_resources(root):
                for profile in profiles.values():
                    select_individuals(root,benchmark,old,pool,min(workers,8),profile,reuse,
                                       snapshot=f"{FOLLOWUP}-archive")
                save(root/FOLLOWUP/"archive-review.json",dict(at=stamp()))
            if not capacity(root,b,workers,profiles[b["profile"]]):
                if not safe_resources(root):
                    time.sleep(180)
                    continue
                # A deep or expensive candidate does not prevent a shallower
                # eligible block from being considered.
                if not (path/"decision.json").exists():
                    save(path/"decision.json",b)
                save(path/"done.json",dict(state="did not fit measured window",at=stamp()))
                continue
            if not (path/"decision.json").exists():
                save(path/"decision.json",b)
                print("Admitted",b["name"],flush=True)
            failed=False
            for age in b["ages"]:
                found=None
                for attempt in range(2):
                    try:
                        found=checkpoint(profiles,root,old,b,age,pool,reuse)
                        if found:
                            break
                        if not safe_resources(root) and time.time()<TRAIN_STOP:
                            time.sleep(180)
                    except Exception:
                        save(path/f"failure-{age}-{attempt}.json",dict(error=traceback.format_exc(),at=stamp()),replace=True)
                if not found:
                    failed=True
                    break
                if b.get("archive_only"):
                    found+=named_references(benchmark,profiles[b["profile"]])
                for repeat in ((1,2) if b["profile"] in FRONTIER or b["name"].startswith(FOLLOWUP) else (1,)):
                    if bench(path/str(age),benchmark,pool,workers,profiles[b["profile"]],b["name"],found,"dev",repeat) is None:
                        failed=True
                        break
                if failed:
                    break
            if b["confirm"] and not failed:
                found+=named_references(benchmark,profiles[b["profile"]])
                for repeat in (1,2):
                    if bench(path/str(age),benchmark,pool,workers,profiles[b["profile"]],b["name"],found,
                             "independent",repeat) is None:
                        failed=True
            save(path/"done.json",dict(state="partial" if failed else "complete",at=stamp()))
            if (b["name"]=="wide-grid" or b["name"].endswith("-frontier-grid")) and not failed:
                select_individuals(root,benchmark,old,pool,min(workers,8),profiles[b["profile"]],reuse,grid_only=True)
            if b["name"] in {f"{FOLLOWUP}-living-confirm-depth",f"{FOLLOWUP}-geometry-depth",
                              f"{FOLLOWUP}-living-coefficients"} and not failed:
                select_individuals(root,benchmark,old,pool,min(workers,8),profiles[b["profile"]],reuse,
                                   snapshot=b["name"])
            try:
                report(root)
            except Exception:
                traceback.print_exc()
        for p in profiles.values():
            if time.time()<CLOSE-180 and safe_resources(root):
                select_individuals(root,benchmark,old,pool,min(workers,8),p,reuse,snapshot=f"{FOLLOWUP}-final")
    report(root)
    if control:
        pool.gate.finish()


def screen(root,benchmark,old,workers):
    """Matched revised-primary and extended replay of archived KL, PPO and anchors."""
    profile=candidates(root,benchmark,old)["wide"]
    registry=read(benchmark/"registration.json")["roster"]
    refs=("Spring","biped-living 74112-randomized","geometry-pilot-207733-randomized-1572864")
    entries=[("parent",record(profile))]+[(f"ref-{r['name']}",r) for r in registry.values() if r["name"] in refs]
    # Freeze both endpoints and three paired careers before reading any new score.
    for age in (BASE,LONG):
        for seed in SEEDS:
            for kl,label in ((0.,"control"),(.5,"kl")):
                path=resolve(root,old,profile,seed,kl,1.,None,age,True)
                entries.append((f"{seed}:{label}-{age}",record(profile,path,age)))
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        for repeat in (1,2):
            bench(root/"archive-comparison",benchmark,pool,workers,profile,"archive-wide",entries,"independent",repeat)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("benchmark",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("--workers",type=int,default=14)
    flags=p.add_mutually_exclusive_group()
    flags.add_argument("--screen",action="store_true")
    flags.add_argument("--preflight",action="store_true")
    flags.add_argument("--frontier-preflight",action="store_true")
    flags.add_argument("--report",action="store_true")
    a=p.parse_args()
    if a.frontier_preflight:
        frontier_preflight(a.root,a.benchmark,a.workers)
    elif a.preflight:
        print(parity(a.root,a.old,candidates(a.root,a.benchmark,a.old)["wide"]),flush=True)
    elif a.screen:
        screen(a.root,a.benchmark,a.old,a.workers)
    elif a.report:
        report(a.root)
    else:
        main(a.root,a.benchmark,a.old,a.workers)
