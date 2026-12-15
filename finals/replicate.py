"""Independent, locked paired replication of the motor result. No reselection."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from batch import location, verify_trials, read, records, train_job, instantiate, write_json
from crossed import cross
from protocol import check, digest, ROOT, DATA, SEEDS, starts, CAMPS, LOCK
from results import one_seed, profile, reduce_rows, table, TABLES, SUMMARY_KEYS
from evaluate import require_close

FOLDER = DATA / "replication"
SPEC = ROOT / "design" / "motor.json"
PAIRS = tuple(70117+31*i for i in range(16))


def new_bank():
    rng = np.random.default_rng([2143704, 927000])
    result = []
    for i in range(32):
        a = rng.integers(69,89) if i%2 else rng.integers(48,69)
        b = rng.integers(165,185) if i%4>=2 else rng.integers(144,165)
        result.append([927000+i,int(a),int(b)])
    return result


def manifest():
    check()
    assert set(PAIRS).isdisjoint(set(sum(SEEDS.values(),[])))
    keys = {s for group in ("study","grid","compare","screen","show") for s,_,_ in starts(group)}
    assert all(k not in keys for k,a,b in new_bank())
    assert read(DATA/"advance"/"choice.json")=={"PPO":3}
    return dict(timing=new_bank(), seeds=list(PAIRS), method="PPO", camps=list(CAMPS[1:]), rate=.0003,
                clip=.2, epochs=10, rounds=1024, n=16, metric="Sleepy,finish,T", mean_at_least=1.,
                positive_at_least=12, original=digest(LOCK), rationale=digest(SPEC.with_name("REPEAT_MOTOR.md")))


def locked():
    x=manifest()
    assert read(SPEC)==x
    return x


def tasks():
    plan=locked()
    for seed in PAIRS:
        for camp in plan["camps"]:
            path=location("replication",seed,camp)
            yield dict(path=path,camp=camp,seed=seed,method="PPO",until=plan["rounds"],
                       rate=plan["rate"],width=plan["clip"])


def train(n):
    jobs=list(tasks())
    with get_context("fork").Pool(n) as pool:
        out=list(pool.imap_unordered(train_job,jobs))
    assert all(out)
    verify_trials("replication",jobs)
    for job in jobs:
        cfg=read(job["path"]/"config.json")
        assert cfg["n_epochs"]==10 and cfg["gae_lambda"]==.95 and cfg["log_std"]==[-.5]*6
    print("All 32 endpoints completed",flush=True)


def run_pair(seed):
    folder=FOLDER/"analysis"/str(seed)
    if (folder/"verified.json").exists():
        for file,h in read(folder/"verified.json")["hashes"].items():
            assert digest(folder/file)==h
        return
    paths={c[0]:location("replication",seed,c) for c in CAMPS[1:]}
    policies={tag:instantiate(path,1024) for tag,path in paths.items()}
    ids={tag:digest(path/"1024.pt") for tag,path in paths.items()}
    assert ids["A"]!=ids["J"]
    cross(seed,policies,ids,new_bank(),folder,pair_only=True)


def evaluate(n):
    verify_trials("replication",list(tasks()))
    with get_context("fork").Pool(n) as pool:
        pool.map(run_pair, PAIRS)


def direct(rows, size):
    """Work directly from natural endpoints without using a fork or precomputed effect."""
    needed={"030":1,"303":1,"000":-1,"333":-1}
    sums={}
    for r in rows:
        if r["track"] in needed and r["camp"] in ("A","J"):
            key=(r["start"],r["track"],r["camp"])
            assert key not in sums
            sums[key]=float(r["finish"])*needed[r["track"]]*(1 if r["camp"]=="J" else -1)
    assert len(sums)==8*size and len({k[0] for k in sums})==size
    return sum(sums.values())/(size*2)


def verify_original():
    records0=records(TABLES/"seed_event.csv")
    for s in SEEDS["study"]:
        natural=records(DATA/"analysis"/str(s)/"races.csv")
        original=[float(r["T"]) for r in records0 if int(r["seed"])==s and r["cut"]=="finish" and r["event"]=="Sleepy"]
        assert len(original)==1
        require_close(original[0],direct(natural,16))


def summarize():
    spec=locked()
    verify_original()
    banks=spec["timing"]
    data,hand,raw=[],[],{}
    for seed in PAIRS:
        folder=FOLDER/"analysis"/str(seed)
        blocks,meets,cells,races,details=one_seed(seed,banks,folder,pair_only=True)
        assert not meets
        for row in blocks:
            del row["medley"]
        raw[seed]=direct(races,len(banks))
        data.extend(blocks)
        hand.extend(cells)
    metrics=[k for k in SUMMARY_KEYS if k not in ("Blitz","medley")]
    rows=reduce_rows(data+[dict(r,event="All") for r in data],["seed","event","cut"],metrics)
    assert len(rows)==16*4*5
    target=[r for r in rows if r["event"]=="Sleepy" and r["cut"]=="finish"]
    assert len(target)==16
    for r in target:
        require_close(r["T"],raw[r["seed"]])
    table("repeat_blocks",data)
    table("repeat_pairs",rows)
    table("repeat_motor",target)
    table("repeat_cells",reduce_rows(hand,["seed","event","direction","donor","controller"],["difference","stay","change"]))
    effect=table("repeat_estimates",profile(rows,["event","cut"],metrics))
    outcome=next(r for r in effect if (r["event"],r["cut"],r["metric"])==("Sleepy","finish","T"))
    decision=dict(mean=float(outcome["mean"]),positive=int(outcome["positive"]),
                  passes=bool(outcome["mean"]>=spec["mean_at_least"] and
                              outcome["positive"]>=spec["positive_at_least"]),specification=digest(SPEC))
    write_json(FOLDER/"result.json",decision)
    print("Sleepy Leg T",decision,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases",nargs="+",choices=["plan","train","evaluate","summarize"])
    parser.add_argument("-j",type=int,default=6)
    a=parser.parse_args()
    for p in a.phases:
        if p=="plan":
            write_json(SPEC,manifest())
        elif p=="train":
            train(a.j)
        elif p=="evaluate":
            evaluate(a.j)
        else:
            summarize()
