"""Resumable collection. An interruption can lose only in-flight starts."""
import argparse
import json
from multiprocessing import get_context
import time

import numpy as np

from rival.track import (BASE,OUT,SPLIT,RUNNERS,TIMES,COUNT,END,DURATION,DELAY,
                         block,entrant,sha,WALK_XML)


def check(data):
    scores,inputs,digests = data
    assert scores.shape==(COUNT,11) and inputs.shape==(COUNT,7)
    assert np.isfinite(scores).all() and np.isfinite(inputs).all()
    assert digests.shape==(COUNT,) and all(len(d)==64 for d in digests)
    t = scores[:,2]
    assert ((0<t)&(t<=END)).all()
    assert np.array_equal(scores[:,3],np.clip(t-TIMES-DELAY,0,DURATION))
    assert np.array_equal(scores[:,4],scores[:,6]-scores[:,5])
    assert np.array_equal(scores[:,8],t>TIMES)
    assert np.array_equal(scores[:,9],t>TIMES+DELAY)
    assert all(r<=l for l,r in zip(scores[:,8],scores[1:,8]))
    assert len(set(digests[scores[:,8]==0]))<=1


def get(job):
    dest,name,key = job
    file = dest/f"{key}.npz"
    if file.exists():
        with np.load(file) as f:
            assert f["key"]==key
            data = (f["result"],f["sensors"],f["proof"])
        check(data)
        return data
    r,z,d = block((name,key))
    check((r,z,d))
    temp = file.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f,key=key,result=r,sensors=z,proof=d)
    temp.replace(file)
    return r,z,d


def collect(name,split,workers):
    if name=="all" and split=="school":
        raise ValueError("No practice on the transfer runner")
    file = OUT/(name+"-"+split+".npz")
    if file.exists():
        raise FileExistsError(file)
    dest = OUT/"traces"/file.stem
    dest.mkdir(parents=True,exist_ok=True)
    manifest = dict(source=sha(BASE/"track.py"),collector=sha(BASE/"collect.py"),
                    protocol=sha(BASE/"PROTOCOL.md"),physics=sha(BASE.parent/"running.py"),
                    runner=entrant(name)["sha256"],body=sha(WALK_XML),starts=list(SPLIT[split]))
    receipt = dest/"source.json"
    if receipt.exists():
        assert json.loads(receipt.read_text())==manifest
    else:
        with receipt.open("x") as f:
            json.dump(manifest,f,indent=2)
    jobs = [(dest,name,k) for k in manifest["starts"]]
    start = time.monotonic()
    rows = []
    with get_context("fork").Pool(workers) as pool:
        for i,item in enumerate(pool.imap(get,jobs),1):
            rows.append(item)
            if i%10==0 or i==len(jobs):
                print(split,name,i,len(jobs),round(time.monotonic()-start,1),flush=True)
    r,z,d = (np.stack(col) for col in zip(*rows))
    temp = file.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f,keys=manifest["starts"],times=TIMES,runner=manifest["runner"],
                            body=manifest["body"],result=r,sensors=z,proof=d)
    temp.replace(file)
    print(split,name,sha(file),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=SPLIT)
    p.add_argument("--runners",choices=RUNNERS,nargs="+",default=RUNNERS)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    for name in a.runners:
        collect(name,a.split,a.workers)
