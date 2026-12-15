"""Measure every training checkpoint of each long biped continuation."""
import csv
from argparse import ArgumentParser
from statistics import mean,stdev
from collections import defaultdict
from math import sqrt
import json
from practice import OUT,ROOT,sha,save
from compare import verify
from survey import evaluate,export

KEYS=list(range(92701,92725))
FOLDER=OUT/"checks/length"
SETTINGS=ROOT/"design/length.json"
STEPS=list(range(0,4097,256))


def table():
    setups=json.loads(SETTINGS.read_text())
    assert len(setups)==6
    for name,cfg in setups.items():
        assert cfg["task"]=="walk" and cfg["rounds"]==cfg["size"]==4096 and cfg["interval"]==256
        for step in STEPS:
            source=f"{name}/{step}"
            yield [source,"walk",source,["walk"],["high"]]


def curves(data):
    raw=defaultdict(dict)
    for r in data:
        _,tag,turn=r["source"].split("/")
        key=int(r["key"])
        idx=(int(tag[-1]),tag[:-1],int(turn))
        assert key not in raw[idx] and r["level"]=="high"
        raw[idx][key]=r
    assert len(raw)==6*len(STEPS)
    for pair in range(3):
        for turn in STEPS:
            a,b=raw[pair,"slow",turn],raw[pair,"usual",turn]
            assert sorted(a)==sorted(b)==KEYS
            if not turn:
                for k in KEYS:
                    assert a[k]["digest"]==b[k]["digest"]
                    if pair==1:
                        assert a[k]["digest"]==raw[0,"slow",0][k]["digest"]
            out=dict(pair=pair,updates=turn,decisions=turn*4096,n=len(KEYS))
            for metric in ("jumps","clean","finish","all_jumps","metres","goal","hits"):
                axes=[]
                for label,d in (("slow",a),("usual",b)):
                    v=[float(d[k][metric]) for k in KEYS]
                    out[label+"_"+metric]=mean(v)
                    axes.append(v)
                change=[s-t for s,t in zip(*axes)]
                out["delta_"+metric]=mean(change)
                out["se_"+metric]=stdev(change)/sqrt(len(KEYS))
            yield out


def audit():
    p=FOLDER
    saved=json.loads((p/"done.json").read_text())
    assert saved=={file:sha(p/file) for file in ("trials/starts.csv","trials/bars.csv","curve.csv")}
    assert json.loads((p/"trials/plan.json").read_text())["keys"]==KEYS
    with (p/"trials/starts.csv").open() as f:
        measured=list(curves(csv.DictReader(f)))
    with (p/"curve.csv").open() as f:
        reference=list(csv.DictReader(f))
    assert len(measured)==len(reference)==3*len(STEPS)
    for a,b in zip(measured,reference):
        assert {k:str(v) for k,v in a.items()}==b
    print(len(reference),"matched budgets",len(KEYS)*len(reference)*2,"races checked")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("-j",type=int,default=5)
    a=p.parse_args()
    if a.plan:
        print(len(list(table())),"checkpoints planned")
    else:
        verify()
        if not a.check:
            FOLDER.mkdir(exist_ok=False,parents=True)
            rows=evaluate(table(),KEYS,FOLDER/"trials",workers=a.j,full=True)
            export(FOLDER/"curve.csv",list(curves(rows)))
            save(FOLDER/"done.json",{file:sha(FOLDER/file) for file in ("trials/starts.csv","trials/bars.csv","curve.csv")})
        audit()
