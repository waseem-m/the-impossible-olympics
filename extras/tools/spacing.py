"""Vary the spacing after the first barrier. Controls through passage stay identical."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
import json
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
from statistics import mean,stdev

import numpy as np

from measure import trial,spec,export
from practice import ROOT,OUT,save,sha
from running import course
from compare import verify

KEYS=tuple(range(92751,92775))
INTERVALS=tuple(range(6,15))
TARGET=OUT/"checks"/"spacing"


def entrants(practice):
    design=json.loads((ROOT/"design/spacing.json").read_text())
    for i in range(3):
        read,zero=(design[f"spacing/{part}{i}"] for part in ("read","zero"))
        assert read["init"]==zero["init"]
        parent=str(Path(read["init"]).relative_to("results").with_suffix(""))
        yield f"parent{i}",parent
        if not practice:
            for who in ("read","zero"):
                yield f"{who}{i}",f"spacing/{who}{i}/{read['rounds']}"


def take(job):
    label,source,key,interval=job
    f,cfg=spec("walk",source)
    buf=BytesIO()
    r,bars=trial(f,cfg,key,"walk","high",record=buf,override={"second_gap":interval})
    first,second=bars[:2]
    nominal=course(key,20,"high")
    gap=int(nominal[1][0]-nominal[0][0])
    anchor=nominal[0][0]
    if gap==interval:
        bare,bare_bars=trial(f,cfg,key,"walk","high")
        assert bare==r and bare_bars==bars
    buf.seek(0)
    with np.load(buf) as data:
        obs=data["bars"]
        np.testing.assert_array_equal(obs[0],nominal[0])
        np.testing.assert_array_equal(obs[:,1],np.asarray(nominal)[:,1])
        np.testing.assert_array_equal(obs[1:,0],np.asarray(nominal)[1:,0]+(interval-gap))
        assert obs[1,0]==anchor+interval
        assert second["x"]==obs[1,0] and len(bars)==7
        step=first["passed"]
        if step<0:
            step=len(data["qpos"])-1
        controls=(step+3)//4
        proof=hashlib.sha256()
        for field in ("qpos","qvel","actions","ctrl"):
            v=data[field][:(step+1 if field.startswith("q") else controls)]
            proof.update(v.tobytes())
    return dict(label=label,source=source,key=key,interval=interval,nominal=gap,first_x=anchor,
                first_h=first["height"],second_h=second["height"],passed=first["passed"],
                step=step,controls=controls,prefix=proof.hexdigest(),digest=r["digest"],
                jump1=first["jump"],jump2=second["jump"],hit2=int(second["hit"]>=0),
                reach2=int(second["cross"]>=0),finish=r["finish"],metres=r["metres"])


def summaries(rows,keys,sources):
    grouped=defaultdict(dict)
    starts=defaultdict(set)
    for row in rows:
        label=row["label"]
        key,space=int(row["key"]),int(row["interval"])
        assert label in sources and row["source"]==sources[label]
        assert key in keys and space in INTERVALS
        assert (key,space) not in grouped[label]
        grouped[label][key,space]=row
        starts[key].add(tuple(row[k] for k in ("first_x","first_h","second_h","nominal")))
    assert all(len(s)==1 for s in starts.values())
    summary=[]
    comparisons=[]
    for label,source in sources.items():
        g=grouped[label]
        for key in keys:
            matched={(g[key,d]["prefix"],g[key,d]["step"],g[key,d]["passed"]) for d in INTERVALS}
            assert len(matched)==1,(label,key,matched)
        out=dict(label=label,source=source,n=len(keys))
        for d in INTERVALS:
            for k in ("jump1","jump2","reach2","hit2"):
                out[f"{k}_{d}"]=sum(int(g[key,d][k]) for key in keys)
        for k in ("jump1","jump2","reach2","hit2"):
            out[k]=mean(int(r[k]) for r in g.values())
        summary.append(out)
        if label.startswith("read"):
            other="zero"+label[-1]
            base=grouped[other]
            for k in ("jump1","jump2","reach2","hit2"):
                contrast={key:mean(int(g[key,d][k])-int(base[key,d][k]) for d in INTERVALS) for key in keys}
                comparisons.append(dict(label=label,other=other,metric=k,n=len(keys),
                    difference=mean(contrast.values()),se=stdev(contrast.values())/sqrt(len(keys))))
    return summary,comparisons


def main(a):
    if not a.practice:
        verify()
    folder=a.practice or TARGET
    keys=(91001,91002) if a.practice else KEYS
    sources=dict(entrants(a.practice))
    jobs=[(label,src,key,space) for label,src in sources.items() for key in keys for space in INTERVALS]
    if not a.check:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/"jobs.json",jobs)
        records=[]
        with get_context("fork").Pool(a.j) as pool:
            for n,row in enumerate(pool.imap(take,jobs,chunksize=1),1):
                records.append(row)
                if n%120==0:
                    print(n,"of",len(jobs),flush=True)
        full,pairs=summaries(records,keys,sources)
        for path,entries in (("records",records),("counts",full),("differences",pairs)):
            export(folder/(path+".csv"),entries)
        save(folder/"verified.json",{f.name:sha(f) for f in folder.iterdir()})
    assert json.loads((folder/"jobs.json").read_text())==[list(x) for x in jobs]
    for f,d in json.loads((folder/"verified.json").read_text()).items():
        assert sha(folder/f)==d
    def load(tag):
        with (folder/(tag+".csv")).open() as f:
            return list(csv.DictReader(f))
    records=load("records")
    assert len(records)==len(jobs)
    full,pairs=summaries(records,keys,sources)
    for path,entries in (("counts",full),("differences",pairs)):
        if entries:
            assert [{k:str(v) for k,v in r.items()} for r in entries]==load(path)
    print("Verified",len(jobs),"races,",len(keys)*len(sources),"identical initial approaches")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--practice",type=Path)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--check",action="store_true")
    main(p.parse_args())

