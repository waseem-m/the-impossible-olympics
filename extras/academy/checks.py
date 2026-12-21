"""Verify a practice ledger independently and score the locked common-rate decision."""
from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import product
import json
from statistics import mean
import numpy as np
from academy.environment import OUT,HOME,LESSONS
from academy.train import BATCH,SLOT,STREAMS,sha,schedule
from academy.timetable import ARMS, PREP, GRAD, snapshots
from running import WALK_XML


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(folder, name, seed, slots):
    p = folder/f"{name}-{seed}"
    meta = json.loads((p/"setup.json").read_text())
    done = json.loads((p/"complete.json").read_text())
    assert sha(p/"0.pt")==meta["initial"]
    assert meta["xml"]==sha(WALK_XML)
    for file,digest in meta["source"].items():
        assert sha(HOME/file)==digest, file
    assert sha(p/f"{slots}.pt")==done["final"]
    assert all((p/f"{u*slots//128}.pt").is_file() for u in snapshots(name))
    expected = schedule(name,slots,seed)
    assert meta["order"]==expected
    settings = meta["settings"]
    assert settings["seed"]==seed
    assert settings["n_steps"]*STREAMS==BATCH
    logs = read(p/"progress.csv")
    assert len(logs)*BATCH==slots*SLOT
    assigned,attempts = Counter(),Counter()
    for i,r in enumerate(logs):
        assert int(r["update"])==i+1 and int(r["steps"])==(i+1)*BATCH
        assert r["skill"]==expected[i*BATCH//SLOT]
        assert int(r["episodes"])==sum(int(r[k]) for k in ("cuts","falls","full"))
        assert all(np.isfinite(float(r[k])) for k in ("reward","value_loss","std","approx_kl","saturation"))
        assigned[r["skill"]] += BATCH
        attempts[r["skill"]] += int(r["episodes"])
    assert assigned==Counter(done["decisions"])
    assert attempts==Counter(done["episodes"])
    assert assigned==Counter({k:expected.count(k)*SLOT for k in LESSONS})
    return dict(arm=name,seed=seed,initial=meta["initial"],final=done["final"],
                decisions=slots*SLOT,seconds=round(done["wall"],3),attempts=sum(attempts.values()),
                falls=sum(int(r["falls"]) for r in logs),
                cuts=sum(int(r["cuts"]) for r in logs),
                hits=sum(int(r["hits"]) for r in logs),
                saturation=round(mean(float(r["saturation"]) for r in logs),6),
                kl=round(mean(float(r["approx_kl"]) for r in logs),6),
                clip=round(mean(float(r["clip_fraction"]) for r in logs),6),
                last_std=round(float(logs[-1]["std"]),6),**done["decisions"])


def audit(group, seeds, slots):
    folder = OUT/group
    rows = []
    for seed in seeds:
        batch = [validate(folder,n,seed,slots) for n in ARMS]
        assert len({r["initial"] for r in batch})==1
        for u,arms in [(28,("academy","no-up")), (3,("academy","revisit"))]:
            hashes = [sha(folder/f"{arm}-{seed}"/f"{u*slots//128}.pt") for arm in arms]
            assert len(set(hashes))==1,(seed,u,arms,hashes)
        rows.extend(batch)
    assert len({r["initial"] for r in rows})==len(seeds)
    with (OUT/(group+"-ledger.csv")).open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(group,"runs",len(rows),"total decisions",sum(r["decisions"] for r in rows))
    return rows


def select():
    rate_scores = {}
    seeds = [3201,3202]
    hashes = set()
    for rate in (22,34):
        ledger = audit("rate"+str(rate), seeds,128)
        hashes.update(r["initial"] for r in ledger)
        rows = read(OUT/f"eval{rate}.csv")
        assert len(rows)==len(seeds)*len(ARMS)*24
        assert {(r["arm"],int(r["seed"]),int(r["key"])) for r in rows}==set(
            product(ARMS,seeds,range(321000,321024)))
        assert all(r["slot"]=="128" and r["skill"]=="race" for r in rows)
        scores = []
        for arm in ARMS:
            sub = [r for r in rows if r["arm"]==arm]
            count = sum(int(r["success"]) for r in sub)
            prefix = sum(int(r["prefix"]) for r in sub)
            print(rate,arm,count,"/",len(sub),prefix,"/",3*len(sub))
            scores.append((3*count+prefix)/(6*len(sub)))
        rate_scores[rate] = mean(scores)
    assert len(hashes)==2
    winner = max(rate_scores,key=lambda rate:(rate_scores[rate],-rate))
    print("common rate",winner,"scores",rate_scores)
    (OUT/"choice.json").write_text(json.dumps(dict(scores=rate_scores,winner=winner),indent=2))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("group")
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--slots",type=int)
    a = p.parse_args()
    if a.group=="screen":
        select()
    else:
        audit(a.group,a.seeds,a.slots)
