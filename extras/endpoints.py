"""Secondary outcomes at fixed training endpoints. Do not select a winner here."""
from collections import defaultdict
from ledger import designs
from tools.matching import pairs
from survey import tests
from running import EVENTS


def contrasts():
    cfg=dict(designs())
    for job,base,changes in pairs():
        a,b=cfg[job],cfg[base]
        task=a["task"]
        assert b["task"]==task and a["rounds"]==b["rounds"]
        assert a.get("init")==b.get("init") and a["seed"]==b["seed"]
        left=job+"/"+str(a["rounds"])
        right=base+"/"+str(b["rounds"])
        if task in ("cat","walk"):
            cases=[(task,h) for h in ("high","varied")]
        elif task=="pool":
            cases=[("pool","")]
        elif ("course" in changes or "only_worlds" in changes):
            cases=[(ev,"") for ev in EVENTS]
        else:
            assert a["course"]==b["course"] and a["course"] in EVENTS
            cases=[(a["course"],"")]
        for event,level in cases:
            yield dict(task=task,event=event,level=level,setting="+".join(changes),
                       first=left,second=right,seed=a["seed"])


def order_sources(task):
    """Two continuation seeds per body, for a secondary test of cue dependence."""
    for q in contrasts():
        if q["task"]==task and q["setting"]=="bar_order" and q["level"]=="high":
            for k in ("first","second"):
                source=q[k]
                yield source.split("/")[1],source


def add_fields(fields):
    done=set()
    for task,field in fields.items():
        done.update((t,s,ev,lev or "") for job in field for _,t,s,ev,lev in tests(job))
    missing=defaultdict(list)
    for r in contrasts():
        t,event,level=(r[k] for k in ("task","event","level"))
        for name in (r["first"],r["second"]):
            if (t,name,event,level) not in done:
                missing[t,name].append((event,level))
                done.add((t,name,event,level))
    for (t,name),cases in missing.items():
        label=name.rsplit("/",1)[0]
        assert all(job[0]!=label for job in fields[t])
        entry=[label,t,name,list(dict.fromkeys(k for k,h in cases))]
        if t in ("cat","walk"):
            entry.append([h for k,h in cases])
        fields[t].append(entry)


def estimates(all_races,difference):
    lines=defaultdict(dict)
    for task,rows in all_races.items():
        for r in rows:
            k=(r["source"],r["event"],r["level"])
            keyed=lines[k]
            # One selected policy can fill two declared roles. Never use
            # those duplicates to inflate sample size or change pairing.
            if r["key"] in keyed:
                earlier=keyed[r["key"]]
                assert all(r[q]==v for q,v in earlier.items() if q!="label")
            keyed[r["key"]]=r
    for row in contrasts():
        event,h,t=(row[k] for k in ("event","level","task"))
        a,b=[list(lines[row[k],event,h].values()) for k in ("first","second")]
        if t=="pool":
            cols=["metres","root","rms_drift"]
        elif t=="physics":
            cols=["metres","finish","goal","seconds","changes"]
            if event in ("moon","ice","leg","mix"):
                cols.append("post2")
        else:
            cols=["jumps","all_jumps","clean","hits","finish","metres"]
        for col in cols:
            yield difference(a,b,col,**row)

