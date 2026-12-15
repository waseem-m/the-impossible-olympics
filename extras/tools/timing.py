"""A schedule stress test, separate from selection and the normal 100-start series."""
from argparse import ArgumentParser
from collections import defaultdict
from io import BytesIO
import csv
import json
from math import sqrt,isclose
from multiprocessing import get_context
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from compare import verify
from measure import spec,trial,export
from practice import OUT,ROOT,save,sha
from running import EVENTS,shifted

KEYS=tuple(range(92651,92699))
DELAYS=(-250,0,250)
INTERVAL=250
OUTCOMES=("finish","metres","seconds","goal","post2")
FOLDER=OUT/"checks/timing"


def entrants(event,doc):
    matches=doc["fields"]["physics"]
    yield "walker","Walker"
    yield "shared",next(row[2] for row in matches if row[0]=="common")
    yield "event",next(row[2] for row in matches if row[0]=="special" and row[3]==[event])
    for arm in ("Exact","Move"):
        yield arm.lower(),f"timed/{event}{arm}/1408"


def run(job):
    event,label,source,key,offset=job
    entry=spec("physics",source)
    buffer=BytesIO()
    r,details=trial(*entry,key,event,record=buffer,override={"move_steps":offset})
    assert not details
    if offset==0:
        raw,_=trial(*entry,key,event)
        assert raw==r
    with np.load(BytesIO(buffer.getvalue())) as a:
        plan=shifted(event,2500,offset)
        np.testing.assert_array_equal(np.asarray(plan),a["plan"])
        m=a["metres"]
        stop=len(m)-1
        at=lambda t:float(m[min(t,stop)])
        begin,b=plan[1][0],plan[-1][0]
        # Last actual pose remains the scoring position after a fall.
        assert isclose(at(b+INTERVAL)-at(b),r["post2"],abs_tol=1.e-12)
        assert at(2500)==r["metres"] and len(a["qpos"])==stop*4+1
        initial=tuple(a[c][0].tobytes().hex() for c in ("qpos","qvel"))
    return dict(event=event,label=label,source=source,key=key,delay=offset,
                onset=begin,restore=b,x_onset=at(begin),x_restore=at(b),x_plus2=at(b+INTERVAL),
                digest=r["digest"],reset="".join(initial),
                **{name:r[name] for name in OUTCOMES})


def summarize(data,keys):
    by=defaultdict(dict)
    starts=defaultdict(set)
    for row in data:
        event,label,key,offset=row["event"],row["label"],int(row["key"]),int(row["delay"])
        joined=by[event,label]
        assert (key,offset) not in joined
        joined[key,offset]=row
        starts[key].add(row["reset"])
        end=1875 if event=="mix" else 1500
        assert int(row["restore"])==end+offset
        assert isclose(float(row["x_plus2"])-float(row["x_restore"]),float(row["post2"]),abs_tol=1.e-12)
    assert sorted(starts)==sorted(keys) and all(len(s)==1 for s in starts.values())
    for (event,label),m in sorted(by.items()):
        assert len(m)==len(DELAYS)*len(keys)
        result=dict(event=event,label=label,n=len(keys),source=m[keys[0],0]["source"])
        for metric in OUTCOMES:
            values={}
            for stem,offset in zip(("early","usual","late"),DELAYS):
                values[stem]=[float(m[key,offset][metric]) for key in keys]
                result[stem+"_"+metric]=mean(values[stem])
            shift=[(a+b)*.5 for a,b in zip(values["early"],values["late"])]
            delta=[j-c for j,c in zip(shift,values["usual"])]
            result["shift_"+metric]=mean(shift)
            result["change_"+metric]=mean(delta)
            result["se_"+metric]=stdev(delta)/sqrt(len(keys)) if len(keys)>1 else None
            if label=="move":
                # Average paired difference for the two timing extremes.
                fixed=by[event,"exact"]
                other=[.5*(float(fixed[key,-250][metric])+float(fixed[key,250][metric])) for key in keys]
                contrast=[a-b for a,b in zip(shift,other)]
                result["over_exact_"+metric]=mean(contrast)
                result["paired_se_"+metric]=stdev(contrast)/sqrt(len(keys)) if len(keys)>1 else None
        yield result


def main(a):
    if a.practice:
        out=a.practice
        keys=(91001,91002)
        candidates={ev:[("event",source)] for ev,source in zip(EVENTS[1:],
          ("noise/moonLow/768","noise/iceWide/896","balance/leg/512","physics8/medley/128"))}
    else:
        doc=verify()
        out=FOLDER
        keys=KEYS
        candidates={ev:list(entrants(ev,doc)) for ev in EVENTS[1:]}
    jobs=[(ev,label,src,key,delta) for key in keys for ev,group in candidates.items()
          for label,src in group for delta in DELAYS]
    if a.check:
        data=json.loads((out/"done.json").read_text())
        assert sha(out/"summary.csv")==data["summary"] and sha(out/"starts.csv")==data["starts"]
        assert json.loads((out/"jobs.json").read_text())==[list(job) for job in jobs]
        with (out/"starts.csv").open() as f:
            rows=list(csv.DictReader(f))
        with (out/"summary.csv").open() as f:
            stored=list(csv.DictReader(f))
        fresh=list(summarize(rows,keys))
        assert len(fresh)==len(stored)==sum(map(len,candidates.values()))
        for old,new in zip(stored,fresh):
            for k,v in new.items():
                assert str(v)==old[k],(k,v,old[k])
        print("Verified",len(rows),"timed races")
        return
    out.mkdir(exist_ok=False,parents=True)
    save(out/"jobs.json",jobs)
    with get_context("fork").Pool(a.j) as pool:
        data=[]
        for item in pool.imap(run,jobs,chunksize=1):
            data.append(item)
            if len(data)%200==0:
                print("Checked",len(data),"of",len(jobs),"races",flush=True)
    summary=list(summarize(data,keys))
    export(out/"starts.csv",data)
    export(out/"summary.csv",summary)
    save(out/"done.json",dict(starts=sha(out/"starts.csv"),summary=sha(out/"summary.csv")))
    print(len(data),"races",len(summary),"entrants")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--practice",type=Path)
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
