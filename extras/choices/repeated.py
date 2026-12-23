"""Rewind exactly by replaying from reset. Only the announcement time may differ."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from choices import access,core
from rival import collect,track

KEYS = {"leg":range(375000,376024),"all":range(375000,375512)}
DEV = {"leg":[370000],"all":[370001]}
PROTOCOL = Path(__file__).parent/"PROTOCOL.md"


def row(job):
    start = process_time()
    r,z,d = collect.get(job)
    return r,z,d,process_time()-start


def generate(dest,name,keys,workers):
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/(name+".npz")
    if path.exists():
        raise FileExistsError(path)
    folder = dest/"runs"/name
    folder.mkdir(parents=True,exist_ok=True)
    runner = track.entrant(name)["sha256"]
    body = core.sha(track.WALK_XML)
    signature = dict(keys=list(keys),name=name,actor=runner,body=body,
                     source=core.sha(Path(__file__)),engine=access.REQUIRED,protocol=core.sha(PROTOCOL))
    receipt = folder/"inputs.json"
    if receipt.is_file():
        assert json.loads(receipt.read_text())==signature
    else:
        receipt.write_text(json.dumps(signature,indent=2)+"\n")
    reused = sum((folder/f"{k}.npz").exists() for k in keys)
    started = monotonic()
    items = []
    with get_context("fork").Pool(workers) as p:
        jobs = [(folder,name,k) for k in keys]
        for i,data in enumerate(p.imap(row,jobs),1):
            items.append(data)
            if i%10==0 or i==len(keys):
                print(name,i,len(keys),round(monotonic()-started,1),flush=True)
    r,z,d = [np.stack(t) for t in list(zip(*items))[:3]]
    cpu = sum(x[-1] for x in items)
    assert np.array_equal(track.TIMES,core.GRID)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,keys=list(keys),runner=runner,body=body,
                            times=track.TIMES,result=r,sensors=z,proof=d)
    core.read(tmp,keys)
    tmp.replace(path)
    if keys==DEV[name]:
        with np.load(track.OUT/f"{name}-smoke.npz") as a,np.load(path) as b:
            for field in ("result","sensors","proof"):
                np.testing.assert_array_equal(a[field][np.isin(a["keys"],keys)],b[field])
    report = dict(**signature,count=r.shape[0]*r.shape[1],total_steps=int(r[:,:,2].sum()),
                  workers=workers,cpu=cpu,seconds=monotonic()-started,reused=reused,digest=core.sha(path))
    with path.with_suffix(".json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--runners",choices=KEYS,nargs="+",default=list(KEYS))
    p.add_argument("--tiny",action="store_true")
    a = p.parse_args()
    for name in a.runners:
        generate(a.dest,name,(DEV if a.tiny else KEYS)[name],a.workers)
