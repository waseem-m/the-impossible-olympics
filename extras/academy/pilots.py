"""Preserve pilot cells including failed starts and validate each against fresh simulation."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from statistics import mean
import numpy as np
from academy.analysis import save
from academy.checks import read
from academy.train import OUT,SLOT,BATCH,sha,schedule
from academy.exam import write
from academy.timetable import ARMS
from academy.environment import EXAMS

EARLY = ("probe1","probe2","solo16","norm16","solo24","norm24","solo32","norm32")
FILES = (*EARLY,"soloFinal","normFinal","popquiz","mid22","mid34","after22","after34",
         "eval22","eval34","horizon22","horizon34")


def starts(name):
    if name.startswith("probe"):
        return 320000,6
    if name in EARLY:
        return 320000,12
    if name.startswith("horizon"):
        return 321204,24
    if name.startswith("eval"):
        return 321000,24
    if name.startswith(("mid","after")):
        return 321100,12
    return 320100,24


def roster(name):
    """Recreate the jobs without reading an earlier score table."""
    if name in EARLY or name in ("soloFinal","normFinal","popquiz"):
        norm = name.startswith("norm") or name=="probe2"
        g = "norm" if norm else "solo"
        arms = ("run","race") if norm else EXAMS
        slot = 8 if name.startswith("probe") else (int(name[-2:]) if name in EARLY else 48)
        spec = [(a,s,slot,a) for a,s in product(sorted(arms),(3101,3102))]
        if name=="popquiz":
            spec = [("up",s,u,"up") for s,u in product((3101,3102),range(0,49,8))]
    else:
        g = "rate"+name[-2:]
        if name.startswith("mid"):
            spec = [(a,3201,u,t) for a in ("academy","no-up") for u in (4,12,28,36)
                    if a=="academy" or u==36 for t in EXAMS[:5]]
        elif name.startswith("after"):
            spec = [(a,3201,128,t) for a,t in product(ARMS,("race",*EXAMS[:5]))]
        elif name.startswith("eval"):
            spec = [(a,s,128,"race") for a,s in product(sorted(ARMS),(3201,3202))]
        else:
            g = "duration"+name[-2:]
            spec = [("direct",3201,256,"race")]
    low,n = starts(name)
    return [(OUT/g/f"{a}-{s}"/f"{u}.pt",t,k) for a,s,u,t in spec for k in range(low,low+n)]


def repeat(name,workers,verify):
    dest = OUT/"retested" if verify else OUT
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/name,roster(name),workers)
    if verify:
        for suffix in (".csv",".bars.csv"):
            old = read(OUT/(name+suffix))
            new = read(dest/(name+suffix))
            for a,b in zip(old,new,strict=True):
                assert a=={k:b[k] for k in a},(name,a,b)


def scoreboard(name,root=OUT):
    rows = defaultdict(list)
    for r in read(root/(name+".csv")):
        rows[r["arm"],int(r["seed"]),int(r["slot"]),r["skill"]].append(r)
    for (a,s,u,t),cases in rows.items():
        v = lambda feature: [float(x[feature]) for x in cases]
        low,count = starts(name)
        assert sorted(v("key"))==list(range(low,low+count))
        yield dict(set=name,arm=a,seed=s,slot=u,task=t,starts=count,passed=int(sum(v("success"))),
                   valid_prefix=mean(v("prefix")),jumps=mean(v("jumps")),metres=mean(v("metres")),
                   support_changes=mean(v("supports")),leads=mean(v("leads")),late=mean(v("late")),
                   falls=sum(x>=0 for x in v("fall")),hits=sum(x>=0 for x in v("hit")))


def cost(group):
    for file in sorted((OUT/group).glob("*/progress.csv")):
        folder = file.parent
        a,s = folder.name.rsplit("-",1)
        cfg = json.loads((folder/"setup.json").read_text())
        logs = read(file)
        slots = len(cfg["order"])
        assert slots*SLOT==len(logs)*BATCH==int(logs[-1]["steps"])
        assert cfg["initial"]==sha(folder/"0.pt")
        expected = schedule(a,slots,int(s))
        assert cfg["order"]==expected
        assert all(row["skill"]==expected[i*BATCH//SLOT] for i,row in enumerate(logs))
        assert all(np.isfinite(float(r[k])) for r in logs for k in ("std","saturation","clip_fraction"))
        if group.startswith("duration"):
            start = OUT/group.replace("duration","rate")/folder.name/"64.pt"
            assert sha(start)==sha(folder/"64.pt")
        yield dict(group=group,arm=a,seed=s,steps=slots*SLOT,seconds=logs[-1]["wall"],
                   episodes=sum(int(r["episodes"]) for r in logs),last_std=logs[-1]["std"],
                   saturation=mean(float(r["saturation"]) for r in logs),
                   updated=sha(folder/f"{slots}.pt"),init=cfg["initial"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--replay",nargs="+",choices=FILES)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    if args.replay:
        for name in args.replay:
            repeat(name,args.workers,args.verify)
        raise SystemExit
    data = [r for f in FILES for r in scoreboard(f,OUT/"retested" if args.verify else OUT)]
    audit = [r for group in ("solo","norm","duration22","duration34") for r in cost(group)]
    assert len(audit)==20
    assert len({r["init"] for r in audit})==3
    rate = json.loads((OUT/"choice.json").read_text())
    for k in ("22","34"):
        records = [d for d in data if d["set"]=="eval"+k]
        assert len(records)==14
        score = mean(.5*(d["passed"]/d["starts"]+d["valid_prefix"]/3.) for d in records)
        assert abs(score-rate["scores"][k])<1e-12
        print(k,"screen",score,"legal",sum(r["passed"] for r in records))
    save(OUT/"pilots.csv",data)
    save(OUT/"prep.csv",audit)
