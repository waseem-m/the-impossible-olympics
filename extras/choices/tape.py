"""Classroom-only alternatives. Preserve all timing outcomes and verify every live decision."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from choices import access, core as c, outcomes as study, play, refine
from rival import game, live_test, track as t

STARTS = range(376100,376124)
RULES = Path(__file__).with_name("CAST.md")
SEED = 7101
METHODS = ("parent","reached","extra320","exact")
RUNNER = "leg"
LOCK = study.PUBLIC/"locked"
TARGET = study.PUBLIC/"classroom"


def choose(rows):
    deltas = [(k,float(rows[k,"parent"]["metres"])-float(rows[k,"reached"]["metres"])) for k in STARTS]
    obvious = next((k for k,d in deltas if d>=8.),max(deltas,key=lambda item:item[1])[0])
    others = [(k,d) for k,d in deltas if k!=obvious]
    reverse = next((k for k,d in others if d<=-8.),min(others,key=lambda item:item[1])[0])
    return [obvious,reverse]


def block(key):
    cpu = process_time()
    decisions = [live_test.play(RUNNER,key,"state",play.rule(LOCK,False,m,SEED)) for m in METHODS]
    costs,body,proof = t.block((RUNNER,key))
    records = []
    for method,(j,h,x,r) in zip(METHODS,decisions,strict=True):
        assert (h,x,r)==(proof[j],costs[j,0],costs[j,4])
        records.append(dict(key=key,method=method,seed=SEED,index=int(j),announce=t.TIMES[j]/t.HZ,
                            metres=x,steps=int(costs[j,2]),recovery=r,survive=int(costs[j,1]),trace=h))
    return records,costs,body,proof,process_time()-cpu


def sources():
    return dict(protocol=c.sha(RULES),actors=c.sha(LOCK/"selection.json"),cast=c.sha(Path(__file__)),
                engine=access.REQUIRED,runner=t.entrant(RUNNER)["sha256"],body=c.sha(t.WALK_XML))


def collect(dest,workers):
    begin = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    play.entries(LOCK,False)
    runs = []
    with get_context("fork").Pool(workers) as pool:
        for i,r in enumerate(pool.imap(block,STARTS),1):
            runs.append(r)
            print(i,len(STARTS),round(monotonic()-begin,2),flush=True)
    games,values,sensors,proof,cpu = zip(*runs,strict=True)
    rows = [r for episode in games for r in episode]
    refine.write(dest/"actual.csv",rows)
    with (dest/"branches.npz").open("xb") as f:
        np.savez_compressed(f,keys=np.asarray(STARTS),outcomes=np.stack(values),
                            readings=np.stack(sensors),proof=np.stack(proof))
    record = dict(sources=sources(),seconds=monotonic()-begin,cpu=sum(cpu),
                  steps_table=int(np.sum(np.stack(values)[:,:,2])),steps_live=sum(v["steps"] for v in rows),
                  keys=choose({(v["key"],v["method"]):v for v in rows}),
                  files={p.name:c.sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


def verify(dest=TARGET):
    doc = study.load(dest/"receipt.json")
    assert sources()==doc["sources"] and all(c.sha(dest/file)==v for file,v in doc["files"].items())
    with np.load(dest/"branches.npz",allow_pickle=False) as z:
        bank = game.Bank(z["keys"],z["outcomes"],z["readings"],z["proof"])
    np.testing.assert_array_equal(bank.keys,STARTS)
    entries = refine.read_rows(dest/"actual.csv")
    assert sum(int(v["steps"]) for v in entries)==doc["steps_live"]
    assert int(bank.outcomes[:,:,2].sum())==doc["steps_table"]
    rows = {}
    for row in entries:
        assert int(row["seed"])==SEED
        k,method,j = int(row["key"]),row["method"],int(row["index"])
        assert k in STARTS and method in METHODS and 0<=j<t.COUNT
        assert (k,method) not in rows
        rows[k,method] = row
        ix = k-STARTS.start
        val = bank.outcomes[ix,j]
        assert row["trace"]==bank.proof[ix,j] and t.TIMES[j]/t.HZ==float(row["announce"])
        assert (float(row["metres"]),int(row["steps"]),float(row["recovery"]),int(row["survive"]))==(
            val[0],val[2],val[4],val[1])
    for m in METHODS:
        expected = [int(rows[k,m]["index"]) for k in STARTS]
        np.testing.assert_array_equal(expected,game.assign(bank,"state",play.rule(LOCK,False,m,SEED)))
    assert doc["keys"]==choose(rows)
    print("Verified",len(entries),"live matches and",len(STARTS)*t.COUNT,"alternatives")
    print("Illustrations",doc["keys"])
    return doc,bank,rows


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--folder",type=Path,default=TARGET)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    if args.collect:
        collect(args.folder,args.workers)
    verify(args.folder)
