"""Compose three phases of one career. Search uses success feedback only during practice."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import gzip
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

import numpy as np
import torch
from academy import bell,environment,exam,examine,umpire
from academy.analysis import save
from academy.export import KEYS,fingerprint,params,outputs
from academy.projection import digest
from academy.train import sha
from teacher import archive as a

HERE = Path(__file__).parent
ARCH = HERE/"evidence/archive"
PUBLIC = HERE/"evidence/next-bar"
SEED = 3302
SCRIPTS = tuple(x for x in product(a.AGES,repeat=3) if len(set(x))>1)
assert len(SCRIPTS)==720


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sources():
    files = [Path(__file__),HERE/"NEXT_BAR.md",ARCH/"receipt.json"]
    files.extend(Path(m.__file__) for m in (a,bell,environment,exam,examine,umpire))
    return {f.name:sha(f) for f in files}


def chronology():
    assert all(sha(ARCH/k)==v for k,v in json.loads((ARCH/"receipt.json").read_text())["inputs"].items())
    return {(v["arm"],int(v["unit"])):v for v in rows(ARCH/"timelines.csv")
            if int(v["seed"])==SEED and v["skill"]=="race"}


def collect_weights(source,dest):
    bank = {}
    for (arm,u),v in chronology().items():
        path = a.source(source,arm,SEED,u)
        w = params(path,f"{arm}-{u}")
        assert v["source"]==sha(path) and fingerprint(w.values())==v["mean"]
        bank.update(w)
    with dest.open("xb") as f:
        np.savez_compressed(f,**bank)


@lru_cache(None)
def actors(path):
    roster = {}
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==2*len(a.AGES)*len(KEYS)
        for (arm,u),v in chronology().items():
            w = [z[f"{arm}-{u}/{k}"] for k in KEYS]
            assert fingerprint(w)==v["mean"]
            roster.setdefault(arm,{})[u] = [torch.from_numpy(x) for x in w]
    return roster


@lru_cache(None)
def references():
    return {(v["arm"],int(v["key"]),int(v["unit"])):v for v in rows(ARCH/"starts.csv")
            if int(v["seed"])==SEED and v["skill"]=="race"}


def random_scripts(arm,key,count):
    indices = np.random.default_rng([67131,a.TYPES.index(arm),key]).choice(len(SCRIPTS),count,replace=False)
    return [SCRIPTS[j] for j in indices]


def episode(weights,key,script):
    cues = [-1]*3
    phase = 0
    active = False
    def policy(x):
        nonlocal phase,active
        n = lane.body.next
        now = bool(x[22])
        if now and cues[n]<0:
            assert not active and n in (phase,phase+1)
            cues[n] = lane.body.t
            phase = n
        active = now
        return outputs(weights[script[phase]],x)
    lane = bell.Lane(policy,key)
    lane.advance(bell.END)
    row,bars = lane.result,lane.bars
    x = lane.poses
    u = lane.actions[:lane.body.t]
    assert np.isfinite(x).all() and len(x)==row["stop"]+1
    assert len(u)==(row["stop"]+3)//4
    extra = {}
    for i in (1,2):
        tick = cues[i]
        early = tick>0 and all(b["jump"] and 0<int(b["check"])<=4*tick for b in bars[:i])
        extra[f"cue{i+1}"] = tick
        extra[f"open{i+1}"] = int(early)
        extra[f"prefix{i+1}"] = fingerprint([x[:4*tick+1],u[:tick]]) if tick>0 else ""
    margin,mm = "",""
    if row["success"]:
        restored = umpire.rebuild(lane.body,x)
        assert all(b["jump"] and b["hit"]<0 for b in restored)
        margin,mm = examine.safety(lane.body,x,bars)
    return dict(**row,actions=len(u),poses=digest(x),motors=digest(u),sweep=margin,mm=mm,**extra)


def extensions(known,i):
    """At a new obstacle, retain the parent and try every *other* age."""
    return [(seq,seq[:i]+(v,)*(3-i)) for seq,data in known.items()
            if int(data[f"open{i+1}"]) for v in a.AGES if v!=seq[i]]


def row(arm,kind,seq,out):
    return dict(arm=arm,kind=kind,u1=seq[0],u2=seq[1],u3=seq[2],**out)


def search(job):
    path,arm,key = job
    cpu = process_time()
    weights = actors(path)[arm]
    pool,records = {},[]
    for age in a.AGES:
        seq = (age,)*3
        pool[seq] = episode(weights,key,seq)
        records.append(row(arm,"archive",seq,pool[seq]))
    for i in (1,2):
        for parent,seq in extensions(pool,i):
            assert seq not in pool
            result = episode(weights,key,seq)
            for col in (f"cue{i+1}",f"prefix{i+1}"):
                assert pool[parent][col]==result[col]
            pool[seq] = result
            records.append(row(arm,"search",seq,result))
    for seq in random_scripts(arm,key,len(pool)-len(a.AGES)):
        records.append(row(arm,"random",seq,episode(weights,key,seq)))
    return records,process_time()-cpu


def blocks(quick):
    if quick:
        key = next(k for k in a.KEYS if any(int(references()["academy",k,u]["prefix"])>=2 for u in a.AGES))
        return [("academy",key)]
    return [(arm,k) for k in a.KEYS for arm in a.TYPES]


def validate(block,arm,key):
    known = {}
    history,trace = {},{}
    iterator = iter(block)
    def pull(kind,seq):
        v = next(iterator)
        assert v["arm"]==arm and int(v["key"])==key and v["kind"]==kind
        assert seq==tuple(int(v[f"u{i}"]) for i in (1,2,3))
        assert int(v["success"])==(v["status"]=="pass")==bool(v["finish"])==bool(v["sweep"])
        assert int(v["actions"])==(int(v["stop"])+3)//4
        assert history.setdefault(seq,v["poses"])==v["poses"]
        assert trace.setdefault(v["poses"],v["motors"])==v["motors"]
        for i in (2,3):
            assert int(v[f"open{i}"]) in (0,1)
            assert bool(v[f"prefix{i}"])==(int(v[f"cue{i}"])>0)
            if int(v[f"open{i}"]):
                assert v[f"prefix{i}"] and int(v["prefix"])>=i-1
        return v
    for u in a.AGES:
        seq = (u,)*3
        known[seq] = v = pull("archive",seq)
        ref = references()[arm,key,u]
        assert all(v[k]==ref[k] for k in ("poses","motors","actions","status","fall","hit","prefix","stop"))
        assert int(v["success"])==0
    for i in (1,2):
        for parent,seq in extensions(known,i):
            assert seq not in known
            known[seq] = v = pull("search",seq)
            for col in (f"cue{i+1}",f"prefix{i+1}"):
                assert known[parent][col]==v[col]
    for seq in random_scripts(arm,key,len(known)-len(a.AGES)):
        pull("random",seq)
    assert next(iterator,None) is None


def analyze(records,quick):
    trials = {}
    for v in records:
        trials.setdefault((v["arm"],int(v["key"])),[]).append(v)
    assert list(trials)==blocks(quick)
    for (arm,key),batch in trials.items():
        validate(batch,arm,key)
    output = []
    for arm in (a.TYPES[:1] if quick else a.TYPES):
        by_key = [batch for (k,_),batch in trials.items() if arm==k]
        for kind in ("archive","search","random"):
            chosen = [v for batch in by_key for v in batch if v["kind"]==kind]
            pool = [[v for v in batch if v["kind"] in ("archive",kind)] for batch in by_key]
            scores = [max(int(v["prefix"]) for v in group) for group in pool]
            wins = [max(int(v["success"]) for v in group) for group in pool]
            output.append(dict(arm=arm,kind=kind,starts=len(pool),count=len(chosen),
                               commands=sum(int(v["actions"]) for v in chosen),
                               paths=len(set(v["poses"] for v in chosen)),
                               attempts_won=sum(int(v["success"]) for v in chosen),
                               one=sum(v>=1 for v in scores),two=sum(v>=2 for v in scores),
                               three=sum(v==3 for v in scores),legal=sum(wins),sensitive=sum(
                                   v["sweep"]=="overlap" for v in chosen),advance=int(kind=="search" and sum(wins)>=6)))
        assert output[-1]["count"]==output[-2]["count"]
    return output


def launch(raw,dest,workers,quick):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    path = dest/"means.npz"
    collect_weights(raw,path)
    actors(path)
    results,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(part,cost) in enumerate(pool.imap(search,[(path,*point) for point in blocks(quick)]),1):
            results.extend(part)
            cpu += cost
            print(i,len(results),round(monotonic()-start,1),flush=True)
    with TemporaryDirectory() as tmp:
        f = Path(tmp)/"runs.csv"
        save(f,results)
        plan = analyze(rows(f),quick)
        (dest/"runs.csv.gz").write_bytes(gzip.compress(f.read_bytes(),mtime=0))
    save(dest/"summary.csv",plan)
    proof = dict(quick=quick,sources=sources(),cpu=cpu,seconds=monotonic()-start,
                 files={f.name:sha(f) for f in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


def verify(dest,quick):
    doc = json.loads((dest/"receipt.json").read_text())
    assert sources()==doc["sources"] and quick==doc["quick"]
    assert all(sha(dest/file)==stamp for file,stamp in doc["files"].items())
    actors(dest/"means.npz")
    with gzip.open(dest/"runs.csv.gz","rt") as f:
        answer = analyze(list(csv.DictReader(f)),quick)
    assert rows(dest/"summary.csv")==[{k:str(v) for k,v in row.items()} for row in answer]
    print((dest/"summary.csv").read_text())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--dest",type=Path,default=PUBLIC)
    p.add_argument("--academy",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    if args.academy:
        launch(args.academy,args.dest,args.workers,args.quick)
    verify(args.dest,args.quick)
