"""Run the timing policy and the defence live. Check traces only after every game ends."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from response import engine as e, games as g, learn as m
from response.pilot import NAMES, read, write
from practice import sha

DEST = g.PUBLIC/"live"


@lru_cache(None)
def first():
    return m.policy(m.restore(),NAMES[0],"soft",m.SEEDS[0])


def game(job):
    method,seed,key = job
    begin = process_time()
    row,x,_ = e.match(key,None,first(),opponent=e.rival(method,seed))
    return dict(**row,observed=m.checksum(x),family=method,opponent=seed),process_time()-begin


def no_warning(key,fn):
    lanes = [e.t.lane(e.RUNNER) for _ in range(2)]
    (a,actor),(b,other) = lanes
    x,_ = a.reset(options=dict(key=key,event="earth"))
    y,_ = b.reset(options=dict(key=key,event="earth"))
    response = e.Response(other,fn)
    digest = sha256()
    buttons = sha256()
    while True:
        u,v = actor(x),response(y)
        assert np.array_equal(x,y) and np.array_equal(u,v)
        x,_,done,_,_ = a.step(u)
        y,_,finish,_,_ = b.step(v)
        assert done==finish and np.array_equal(a.data.qpos,b.data.qpos)
        assert np.array_equal(a.data.qvel,b.data.qvel) and np.array_equal(a.data.ctrl,b.data.ctrl)
        buttons.update(u.tobytes())
        digest.update(a.data.qpos.tobytes())
        if done:
            break
    assert response.inputs is None and response.picked is None and not response.masked
    return dict(key=key,steps=a.t,metres=a.x,alive=int(not a.fallen),trace=digest.hexdigest(),
                commands=buttons.hexdigest(),consulted=0)


def control(key):
    begin = process_time()
    row = no_warning(key,first())
    return row,process_time()-begin


def version():
    return dict(model=sha(m.OUTPUT/"receipt.json"),selectors=sha(Path(m.__file__)),
                source=sha(Path(__file__)),athlete=e.ACTOR,rivals=e.IDENTITY,checks=e.CHECKS)


def play(dest,workers):
    begin = monotonic()
    e.authority()
    first()
    jobs,_ = g.design("exam")
    dest.mkdir(parents=True,exist_ok=False)
    cpu = 0.
    rows,others = [],[]
    with get_context("fork").Pool(workers) as pool:
        for j,(row,cost) in enumerate(pool.imap(game,jobs),1):
            rows.append(row)
            cpu += cost
            if j%24==0:
                print(j,len(jobs),round(monotonic()-begin,1),flush=True)
        for row,cost in pool.imap(control,g.RANGES[1][:12]):
            others.append(row)
            cpu += cost
    write(dest/"actual.csv",rows)
    write(dest/"clean.csv",others)
    receipt = dict(provenance=version(),workers=workers,seconds=monotonic()-begin,cpu=cpu,
                   played=sum(r["stop"] for r in rows),extra=2*sum(r["steps"] for r in others),
                   files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def compare(dest):
    receipts = json.loads((dest/"receipt.json").read_text())
    assert receipts["provenance"]==version() and all(sha(dest/p)==h for p,h in receipts["files"].items())
    rows,clean = read(dest/"actual.csv"),read(dest/"clean.csv")
    plan,_ = g.design("exam")
    x,details = g.inspect("exam")
    previous = read(g.PUBLIC/"exam/responses.csv")
    ix = m.ORDER.index((NAMES[0],"soft",m.SEEDS[0]))
    choices = m.decisions(m.restore(),x[0])[ix]
    assert len(rows)==len(plan) and len(clean)==12
    for j,(item,attack) in enumerate(zip(rows,plan,strict=True)):
        assert (item["family"],int(item["opponent"]),int(item["key"]))==attack
        slot = int(details["slot"][0,j,0])
        assert int(item["slot"])==slot and item["observed"]==m.checksum(x[0,j])
        picked = int(choices[j])
        ref = previous[j*len(e.LAGS)+picked]
        assert ref["planned"]==str(e.LAGS[picked])
        for k,v in ref.items():
            if k not in ("planned","kind"):
                assert item[k]==v,(j,k,item[k],v)
    assert receipts["played"]==sum(int(r["stop"]) for r in rows)
    assert receipts["extra"]==2*sum(int(r["steps"]) for r in clean)
    for key,r in zip(g.RANGES[1][:12],clean,strict=True):
        assert (int(r["key"]),int(r["consulted"]))==(key,0)
        assert len(bytes.fromhex(r["commands"]))==len(bytes.fromhex(r["trace"]))==32
    print("Replayed all",len(rows),"games and",len(clean),"clean pairs")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--run",type=Path)
    a.add_argument("--workers",type=int,default=2)
    o = a.parse_args()
    if o.run:
        play(o.run,o.workers)
    else:
        compare(DEST)
