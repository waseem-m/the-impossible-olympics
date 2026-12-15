"""Publish the complete matched-start scorebook as a local, read-only JS file."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import isclose
from compare import KEYS, DEST, verify, assess
from practice import ROOT, sha
from findings import rows, split
from running import EVENTS


def compact(dataset,keylist):
    # CSV remains canonical. Display numbers are rounded only after checking.
    data={}
    for task in ("cat","walk","pool","physics"):
        root=dataset/task
        raw=rows(root/"starts.csv")
        races=split(raw,"event","level","label")
        checks=split(rows(root/"summary.csv"),"event","level","label")
        assert set(races)==set(checks)
        hurdles=task in ("cat","walk")
        if hurdles:
            gates=split(rows(root/"bars.csv"),"level","label","key")
        for q,group in races.items():
            event,level,label=q
            card=data.setdefault(event+(("/"+level) if level else ""),dict(
                task=task,level=level,event=event,lanes={},course=[]))
            lane=card["lanes"][label]=dict(source=group[0]["source"],runs=[])
            g=sorted(group,key=lambda r:int(r["key"]))
            assert [int(x["key"]) for x in g]==keylist
            routes=[]
            for r in g:
                assert lane["source"]==r["source"]
                base=dict(metres=float(r["metres"]),seconds=float(r["seconds"]),finish=int(r["finish"]))
                if hurdles:
                    b=sorted(gates[level,label,r["key"]],key=lambda v:int(v["bar"]))
                    assert [int(v["bar"]) for v in b]==list(range(1,8))
                    routes.append([[float(v["x"]),round(100*float(v["height"]))] for v in b])
                    status=[]
                    for v in b:
                        hit=int(v["hit"])>=0
                        if v["jump"]=="1":
                            assert v["clean"]=="1" and not hit and v["stable"]=="1"
                            status.append("J")
                        elif hit:
                            status.append("H")
                        elif v["clean"]=="1":
                            status.append("P")
                        elif int(v["cross"])>=0:
                            status.append("C")
                        else:
                            status.append("-")
                    base.update(jumps=status.count("J"),hits=status.count("H"),
                                clean=status.count("J")+status.count("P"),
                                all_jumps=int(status.count("J")==7 and base["finish"]),
                                bars="".join(status))
                    assert all(base[k]==int(r[k]) for k in ("jumps","hits","clean","all_jumps"))
                elif task=="pool":
                    base.update(root=float(r["root"]),rms_drift=float(r["rms_drift"]))
                else:
                    assert event in EVENTS
                    times=(5,10,15,20) if event=="mix" else (5,12,14,20)
                    x=[0.]+[float(r["x"+str(i)]) for i in times]
                    assert x[-1]==base["metres"]
                    base.update(goal=int(r["goal"]),changes=int(r["changes"]),late=int(r["late"]),
                                splits=[b-a for a,b in zip(x,x[1:])])
                    if event!="mix":
                        assert base["splits"][2]==float(r["post2"])
                    else:
                        assert float(r["x17"])-float(r["x15"])==float(r["post2"])
                    if event!="earth":
                        base["post2"]=float(r["post2"])
                lane["runs"].append(base)
            if hurdles:
                if card["course"]:
                    assert routes==card["course"]
                card["course"]=routes
            numeric=[k for k,v in base.items() if type(v) in (int,float)]
            lane["means"]={k:mean(r[k] for r in lane["runs"]) for k in numeric}
            check,=checks[q]
            for k,v in lane["means"].items():
                assert isclose(v,float(check[k]),abs_tol=1e-10),(k,q,v,check[k])
            for r in lane["runs"]:
                for k in numeric:
                    if isinstance(r[k],float):
                        r[k]=round(r[k],7)
                if "splits" in r:
                    r["splits"]=[round(v,7) for v in r["splits"]]
    return data


def publish(folder,keys,output,practice=False):
    obj=dict(keys=keys,cards=compact(folder,keys),practice=practice,
             hashes={str(p.relative_to(folder)):sha(p) for p in sorted(folder.glob("*/*.csv"))
                     if p.name in ("summary.csv","starts.csv","bars.csv")})
    output.write_text("window.BOOK="+json.dumps(obj,separators=(",",":"),allow_nan=False)+";\n")
    print(len(obj["cards"]),"events and courses",sum(len(c["lanes"])*len(keys) for c in obj["cards"].values()),
          "paired scores",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--practice",type=Path)
    args=p.parse_args()
    if args.practice:
        ids=json.loads((args.practice/"practice.json").read_text())["keys"]
        publish(args.practice,ids,args.practice/"score-data.js",True)
    else:
        assess(verify(),DEST)
        publish(DEST,KEYS,ROOT/"player"/"score-data.js")

