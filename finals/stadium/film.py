"""Freeze film motion independently of frames. No dependency on pilot videos or the test data."""
import argparse
import json
from pathlib import Path

import numpy as np

from actors import actor
from arena import DEFAULT, script
from batch import location, dump, read, write_json, instantiate
from protocol import SEEDS, CAMPS, METHODS, check, starts, digest
from forks import prefix, fork, hash_array
from arena import Race
from rules import award, rank
from capture import capture, metrics
from settings import LEVELS, GROWTH, CLOSE, EVENTS
from optics import dolly


def cache(name, rows, tape, start, a, b, files, **extra):
    fields=["pose","x","hits","slip","contact","q","raw_controls"]
    data={field:np.stack([r[field] for r in rows]) for field in fields}
    data["tape"]=tape
    path=Path("cache")/(name+".npz")
    if path.exists():
        with np.load(path) as old:
            for key in data:
                np.testing.assert_array_equal(old[key],data[key])
    else:
        np.savez_compressed(path,**data)
    dist=data["x"][:,-1]
    return dict(seed=start,a=a,b=b,metres=dist.tolist(),
                paths=[hash_array(q) for q in data["q"]],
                actors={str(p.name)+"_"+str(i):digest(p) for i,p in enumerate(files)},**extra)


def shoot(smoke=False):
    assert LEVELS==DEFAULT
    check()
    seed=SEEDS["grid" if smoke else "study"][0]
    def directory(camp):
        if smoke:
            return location("grid",seed,camp if camp!="Blitz" else "Atlas","PPO",3 if camp!="Blitz" else 2)
        return location("study",seed,camp)
    epoch=256 if smoke else 1024
    files=[directory(camp)/f"{epoch}.pt" for camp in CAMPS]
    policies=list(map(actor,files))
    bank=starts("show")
    results={}
    report=[]
    points=np.zeros(3)
    for event in range(6):
        start,a,b=bank[min(event,4)]
        if event>=4:
            a,b=64,192
            tape=np.repeat([0,1,2,0] if event==4 else [0,2,1,0],64)
        else:
            tape=script(0,event,a,b)
        rows=[]
        for j,policy in enumerate(policies):
            r=capture(start,policy,tape)
            rows.append(r)
            if event in (1,2,3):
                earth=capture(start,policy,script())
                np.testing.assert_array_equal(r["q"][:5*a+1],earth["q"][:5*a+1])
                for label,path in (("earth",earth),("current",r)):
                    np.savez_compressed(f"cache/{event}-{j}-{label}.npz",**path)
                    for phase,x,y in (("approach",5*a-200,5*a),("during",5*a,5*b),("recovery",5*b,5*b+200)):
                        report.append(dict(event=event,athlete=CAMPS[j],case=label,phase=phase,
                                           **metrics(path,x,y)))
                if event==2 and j==1:
                    results["ghost"]=cache("ghost",[earth,r],tape,start,a,b,[files[j]],subject=j)
        metres=[r["x"][-1] for r in rows]
        totals=points+award(metres)
        if event<4:
            points=totals
        gap=np.sort(metres)[-1]-np.sort(metres)[-2]
        pos=np.stack([r["x"] for r in rows])
        cam,scale=dolly(pos)
        assert cam[0]==13 and scale[0]==48
        pixels=960+(pos-cam)*scale
        assert pixels.min()>0 and pixels.max()<1920
        results[str(event)]=cache(str(event),rows,tape,start,a,b,files,
            close=bool(gap<=CLOSE),points=totals.tolist(),places=rank(totals).tolist(),
            max_view_m=float((1920/scale).max()),event=EVENTS[event],trio=seed)
        print(event,np.round(metres,2),totals,round(results[str(event)]["max_view_m"],1),flush=True)
    # Four checkpoints of the very same athlete on the qualifier's starting state.
    start,a,b=bank[0]
    files2=[directory("Blitz")/f"{min(n,epoch)}.pt" for n in GROWTH]
    runs=[capture(start,actor(w),script()) for w in files2]
    results["growth"]=cache("growth",runs,script(),start,a,b,files2,epochs=GROWTH)
    assert results["0"]["paths"][0]==results["growth"]["paths"][-1]
    # Upper lanes stay, lower lanes change. In each pair Atlas drives first, Jolt second.
    start,a,b=bank[2]
    for donor in (1,2):
        paths=[]
        e=Race()
        donor_net=instantiate(directory(CAMPS[donor]),epoch)
        q=prefix(e,donor_net,start,0,a)
        for x in (0,2):
            for j in (1,2):
                tape=script(0,x,a,b)
                z=capture(start,policies[donor],tape,policies[j],a)
                qs,us=fork(e,q,instantiate(directory(CAMPS[j]),epoch),a,tape)
                np.testing.assert_array_equal(qs[:,1:19],z["q"][a*5::5])
                np.testing.assert_array_equal(us,z["raw_controls"][a:])
                paths.append(z)
        e.close()
        for z in paths[1:]:
            np.testing.assert_array_equal(z["q"][:5*a+1],paths[0]["q"][:5*a+1])
        results[f"swap{donor}"]=cache(f"swap{donor}",paths,tape,start,a,b,files[1:],
                                       donor=donor,snapshot=hash_array(q))
        assert results[f"swap{donor}"]["paths"][1+donor]==results["2"]["paths"][donor]
    write_json(Path("cache/verified.json"),results)
    out=Path("measurements.csv")
    if out.exists():
        import csv
        with out.open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in report]
    else:
        dump(out,report)


def algorithms():
    seed=SEEDS["compare"][0]
    start,a,b=starts("compare")[0]
    files=[location("compare",seed,"Jolt",m)/"512.pt" for m in METHODS]
    tape=script(0,2,a,b)
    paths=[capture(start,actor(w),tape) for w in files]
    record=cache("methods",paths,tape,start,a,b,files,methods=METHODS,seed_training=seed)
    import csv
    for w,r in zip(files,paths):
        with (w.parent/"val512.csv").open() as f:
            row=next(v for v in csv.DictReader(f) if int(v["start"])==start and v["track"]=="020")
        assert float(row["metres"])==r["x"][-1]
    write_json(Path("cache/methods.json"),record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods",action="store_true")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.methods:
        algorithms()
    else:
        if args.smoke:
            import os
            Path("cache/smoke/cache").mkdir(parents=True,exist_ok=True)
            os.chdir("cache/smoke")
        shoot(args.smoke)
