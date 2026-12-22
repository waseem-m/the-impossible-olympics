"""Register all classroom examples, including failures, without touching the timing challenge."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from rival import booth,evaluate as ev,live_test as live,track as t

KEYS = range(374002,374014)
SEED = ev.SEEDS[0]


@lru_cache(None)
def policy(grid):
    src = t.OUT/grid
    info = json.loads((src/"selection.json").read_text())
    assert not info["tiny"] and info["protocol"]==t.sha(t.BASE/"PROTOCOL.md")
    assert info["training"]==t.sha(src/"training.csv")
    meta,d = ev.trainer(grid,"state",info["mode"]["state"],SEED,False)
    return ev.ruler(d/"final.pt"),meta["final"],info["best"]


def collect(job):
    grid,runner,key,dest = job
    actor,h,fixed = policy(grid)
    pick,digest,metres,recovery = live.play(runner,key,"state",actor)
    records,poses = [],[]
    for label,j in (("clock",fixed[runner]),("PPO",pick)):
        v,_,_,proof,q = t.simulate(runner,key,j,True)
        if label=="PPO":
            assert proof==digest and metres==v[0] and recovery==v[4]
        assert len(q)==int(v[2])*4+1
        np.testing.assert_allclose(q[-1,0]-q[0,0],v[0],rtol=0,atol=1e-12)
        records.append(dict(runner=runner,key=key,method=label,actor=h,index=j,
                            announcement=t.TIMES[j]/t.HZ,metres=v[0],survived=int(v[1]),
                            steps=int(v[2]),weak=int(v[3]),recovery=v[4],trace=proof,
                            poses=sha256(q.tobytes()).hexdigest()))
        poses.append(q)
    common = min(len(poses[0]),len(poses[1]),4*int(t.TIMES[min(fixed[runner],pick)])+1)
    np.testing.assert_array_equal(poses[0][:common],poses[1][:common])
    if fixed[runner]==pick:
        np.testing.assert_array_equal(*poses)
    with (dest/f"{runner}-{key}.npz").open("xb") as file:
        np.savez_compressed(file,clock=poses[0],actor=poses[1])
    return records


def selected(rows):
    output = {}
    for n in t.RUNNERS:
        trials = [r for r in rows if r["runner"]==n]
        old,new = trials[::2],trials[1::2]
        assert [int(r["key"]) for r in old]==[int(r["key"]) for r in new]==list(KEYS)
        delta = np.array([float(p["metres"])-float(q["metres"]) for p,q in zip(old,new)])
        signed = delta if n=="leg" else -delta
        qualifies = np.flatnonzero(signed>=8)
        index = int(qualifies[0]) if len(qualifies) else int(signed.argmax())
        output[n] = dict(key=KEYS[index],rule="threshold" if len(qualifies) else "extreme",
                         difference=delta[index],won=int((delta>0).sum()),lost=int((delta<0).sum()),
                         tied=int((delta==0).sum()),total=len(delta),mean=delta.mean())
    return output


def verify_audience(job):
    grid,runner,key = job
    actor,_,_ = policy(grid)
    original = json.loads((t.OUT/f"audience/{runner}-{key}.json").read_text())
    repeat = booth.races(runner,key)
    assert original==repeat
    j,h,x,r = live.play(runner,key,"state",actor)
    assert original["times"][j]["digest"]==h and original["times"][j]["r"][0]==x
    assert original["times"][j]["r"][4]==r
    built = json.loads((t.OUT/"audience/release/verification.json").read_text())
    heat, = [e for e in built["games"] if e["walker"]==repeat["walker"] and e["key"]==key]
    assert heat["actor"]==j
    for i,ref in enumerate(repeat["times"]):
        assert ref["t"]==t.TIMES[i]/t.HZ and ref["microns"]<600.01
        assert heat["times"][i]=={k:v for k,v in ref.items() if k!="path"}
    return dict(runner=runner,key=key,verified=len(repeat["times"]),index=j,distance=x,trace=h,
                max_microns=max(e["microns"] for e in repeat["times"]))


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("mode",choices=("film","booth"))
    a.add_argument("dest",type=Path)
    a.add_argument("--grid",default="grid")
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    args.dest.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(args.workers) as p:
        if args.mode=="film":
            jobs = [(args.grid,n,k,args.dest) for n in t.RUNNERS for k in KEYS]
            rows = []
            for a,b in p.imap(collect,jobs):
                print(a["runner"],a["key"],round(a["metres"]-b["metres"],3),flush=True)
                rows.extend((a,b))
            ev.export(args.dest/"examples.csv",rows)
            data = dict(cast=selected(rows),source=t.sha(t.BASE/"SHOW.md"),program=t.sha(Path(__file__)),
                        examples=t.sha(args.dest/"examples.csv"))
            (args.dest/"cast.json").write_text(json.dumps(data,indent=2)+"\n")
            print(data)
        else:
            jobs = [(args.grid,n,k) for n in t.RUNNERS for k in booth.DEMO]
            rows = list(p.imap(verify_audience,jobs))
            ev.export(args.dest/"repeat.csv",rows)
            print(sum(r["verified"] for r in rows),"verified traces")
