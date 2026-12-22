"""Audit short apprenticeship, matched supervised transfer and new unaided PPO pilots."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time,monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.exam import trial
from academy.export import fingerprint
from academy.projection import digest
from academy.train import sha,SLOT
from clinic import adviser as ad,approach as ap,compare as c,pairs,sight
from clinic.pilots import BASE,read

SCREEN = ("adviser","approach")
SOURCES = dict(adviser="assisted-scores",approach="ppo-scores",paired="paired-scores")
PRIMARY = (("query-original","frozen"),("query-original","demo-original"),
           ("demo-preview","demo-original"))
NATIVE = ("demo-original","query-original")
STATUS = ("contact","fall","miss","invalid","timeout","pass")


def doc(path):
    return json.loads(path.read_text())


def blueprint(kind):
    if kind=="paired":
        return "adviser",pairs.PEERS,pairs.ARMS,pairs.STARTS,ad.MARKS
    assert kind in SCREEN
    return kind,ad.PARENTS,tuple(c.PROBES[kind]),ap.STARTS,(ad.MARKS if kind=="adviser" else ap.MARKS)


def compact(file):
    state = torch.load(file,map_location="cpu",weights_only=True)
    w = {k:state[k].clone() for k in sight.KEYS}
    assert w[sight.FIRST].shape==(64,sight.WIDTH)
    assert all(v.isfinite().all() for v in w.values())
    if not torch.count_nonzero(w[sight.FIRST][:,sight.BASE:]).item():
        w[sight.FIRST] = w[sight.FIRST][:,:sight.BASE].contiguous()
    return w


def release(root,kind,out):
    scores = root/SOURCES[kind]
    stamp = doc(scores/"receipt.json")
    study,students,arms,keys,marks = blueprint(kind)
    assert tuple(stamp["parents"])==students and stamp["keys"]==list(keys)
    assert (stamp["study"],tuple(stamp["arms"]),tuple(stamp["marks"]))==(study,arms,marks)
    assert stamp["referee"]==sha(Path(c.__file__))
    assert set(stamp["files"])=={"lineages.json","progress.csv","starts.csv","summary.csv"}
    out.mkdir(parents=True,exist_ok=False)
    for name,stamp_hash in stamp["files"].items():
        assert sha(scores/name)==stamp_hash
        data = (scores/name).read_bytes()
        if name=="starts.csv":
            (out/"starts.csv.gz").write_bytes(gzip.compress(data,mtime=0))
        elif name!="progress.csv":
            (out/name).write_bytes(data)
    (out/"receipt.json").write_bytes((scores/"receipt.json").read_bytes())
    actors,roster,bills,records = {},[],[],[]
    for s in students:
        with c.Students(seed=s) as group:
            original,proof = group.source("academy",128)
            index = []
            for arm in arms:
                path = root/kind/ad.name("academy",s,arm)
                credit,logs = c.check_fit(path,study,arm,original,proof,marks,keys)
                records.append(credit)
                w = compact(path/f"{marks[-1]}.pt")
                width = w[sight.FIRST].shape[1]
                assert (width==64)==(credit["mode"]=="original")
                for j,v in enumerate(w.values()):
                    actors[f"{s}/{arm}/{j}"] = v.numpy()
                roster.append(dict(parent=s,arm=arm,width=width,
                                   snapshot=credit["snapshots"][str(marks[-1])],
                                   mean=fingerprint(v.numpy() for v in w.values())))
                cost = dict(parent=s,arm=arm,steps=credit["steps"],optimizer=credit["optimizer"],
                            queries=credit.get("queries",0),presentations=credit["optimizer"]*256,
                            cpu=credit["cpu"],seconds=credit["seconds"])
                if study=="adviser":
                    cost["teacher_actions"] = sum(int(r["teacher_actions"]) for r in logs)
                    cost["starts"] = sum(int(r["starts"]) for r in logs)
                    cost["last_mse"] = float(logs[-1]["mse"])
                    index.append(tuple(row["samples"] for row in logs))
                bills.append(cost)
            if index:
                assert len(set(index))==1
    assert records==doc(out/"lineages.json")
    save(out/"ledger.csv",bills)
    save(out/"roster.csv",roster)
    with (out/"students.npz").open("xb") as f:
        np.savez_compressed(f,**actors)
    record = dict(kind=kind,source=sha(Path(__file__)),rules=sha(BASE.parent/(
                 "TRANSFER.md" if kind=="paired" else "APPROACH.md")),
                 files={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/"published.json").write_text(json.dumps(record,indent=2)+"\n")


def restore(archive,row):
    key = f"{row['parent']}/{row['arm']}"
    w = {k:torch.from_numpy(archive[f"{key}/{i}"]) for i,k in enumerate(sight.KEYS)}
    assert w[sight.FIRST].shape==(64,int(row["width"]))
    assert fingerprint(t.numpy() for t in w.values())==row["mean"]
    return w


def check(folder,kind):
    record = doc(folder/"published.json")
    assert record["source"]==sha(Path(__file__)) and record["kind"]==kind
    assert record["rules"]==sha(BASE.parent/("TRANSFER.md" if kind=="paired" else "APPROACH.md"))
    for file,stamp in record["files"].items():
        assert Path(file).name==file and sha(folder/file)==stamp
    study,students,arms,keys,marks = blueprint(kind)
    stamp = doc(folder/"receipt.json")
    assert stamp["referee"]==sha(Path(c.__file__))
    assert (stamp["study"],tuple(stamp["arms"]),tuple(stamp["marks"]))==(study,arms,marks)
    assert stamp["keys"]==list(keys) and stamp["parents"]==list(students)
    assert digest(np.frombuffer(gzip.decompress((folder/"starts.csv.gz").read_bytes()),dtype=np.uint8))==stamp["files"]["starts.csv"]
    for item in ("summary.csv","lineages.json"):
        assert sha(folder/item)==stamp["files"][item]
    manifest = read(folder/"roster.csv")
    evidence = doc(folder/"lineages.json")
    ledger = read(folder/"ledger.csv")
    slots = [(s,a) for s in students for a in arms]
    with np.load(folder/"students.npz",allow_pickle=False) as z:
        assert len(z.files)==len(slots)*6
        for (s,a),m,record,bill in zip(slots,manifest,evidence,ledger,strict=True):
            assert (s,a)==(int(m["parent"]),m["arm"])==(record["parent"],record["arm"])
            assert (s,a)==(int(bill["parent"]),bill["arm"])
            assert record["proof"]["unit"]==128 and record["proof"]["arm"]=="academy"
            assert record["snapshots"][str(marks[-1])]==m["snapshot"]
            assert record["hashes"]==(ad.files() if study=="adviser" else ap.files())
            assert record["steps"]==int(bill["steps"])==marks[-1]*(ad.ROWS if study=="adviser" else SLOT)
            assert int(bill["optimizer"])==record["optimizer"]
            if study=="adviser":
                assert int(bill["queries"])==record["steps"]==record["queries"]
                assert record["teacher"]==sight.visitor()["sha256"]
                assert record["optimizer"]==marks[-1]*ad.STEPS
            else:
                assert int(bill["queries"])==0 and record["optimizer"]==marks[-1]*16*56
            w = restore(z,m)
            assert (w[sight.FIRST].shape[1]==64)==(record["mode"]=="original")
    records = read(folder/"starts.csv.gz")
    plan = [(s,a,k,key) for s in students for a,k in
            [("frozen",0),*((a,k) for a in arms for k in marks[1:])] for key in keys]
    plan += [(0,"Spring",0,key) for key in keys]
    for data,goal in zip(records,plan,strict=True):
        assert (int(data["parent"]),data["arm"],int(data["mark"]),int(data["key"]))==goal
        assert data["skill"]=="race" and data["status"] in STATUS
        assert int(data["success"])==(data["status"]=="pass")==bool(data["finish"])==bool(data["sweep"])
        assert 0<=int(data["prefix"])<=int(data["jumps"])<=3
        assert int(data["extra"])==goal[2]*(ad.ROWS if study=="adviser" else SLOT)
        assert data["sweep"] in ("","separated","overlap","unresolved")
    with TemporaryDirectory() as temp:
        dest = Path(temp)/"table.csv"
        save(dest,c.summarize(records))
        assert dest.read_bytes()==(folder/"summary.csv").read_bytes()
    return records


def examine(job):
    path,row = job
    start = process_time()
    key = int(row["key"])
    result,_,body = trial(path,"race",key)
    q = body.trace[:result["stop"]+1]
    assert digest(q)==row["trace"]
    for k,v in result.items():
        if v is None:
            assert row[k]==""
        elif isinstance(v,(float,np.floating)):
            assert np.isclose(v,float(row[k]),atol=5e-8,rtol=0.,equal_nan=True),k
        else:
            assert str(v)==row[k],(k,str(v),row[k])
    return dict(seed=int(row["parent"]),arm=row["arm"],key=key,trace=row["trace"],
                legal=result["success"],ticks=result["stop"]),process_time()-start


def repeat(folder,kind,records,dest,workers):
    _,students,arms,keys,marks = blueprint(kind)
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    jobs = []
    with TemporaryDirectory() as temp,np.load(folder/"students.npz",allow_pickle=False) as z:
        for entry in read(folder/"roster.csv"):
            if int(entry["width"])!=64:
                continue
            w = restore(z,entry)
            assert w[sight.FIRST].shape==(64,64)
            src = Path(temp)/f"{entry['parent']}-{entry['arm']}.pt"
            torch.save(w,src)
            jobs.extend((src,d) for d in records if d["parent"]==entry["parent"] and
                        d["arm"]==entry["arm"] and int(d["mark"])==marks[-1])
        assert len(jobs)==len(students)*2*len(keys)
        with get_context("fork").Pool(workers) as pool:
            outcomes = list(pool.imap(examine,jobs,chunksize=6))
    save(dest/"native.csv",[r for r,_ in outcomes])
    bill = dict(source=sha(Path(__file__)),actors=sha(folder/"students.npz"),
                rows=len(jobs),kind=kind,seconds=monotonic()-start,cpu=sum(t for _,t in outcomes),
                native=sha(dest/"native.csv"),steps=sum((r["ticks"]+3)//4 for r,_ in outcomes))
    (dest/"receipt.json").write_text(json.dumps(bill,indent=2)+"\n")


def verify_repeat(folder,records,where):
    stamp = doc(where/"receipt.json")
    assert stamp["source"]==sha(Path(__file__)) and stamp["actors"]==sha(folder/"students.npz")
    assert stamp["native"]==sha(where/"native.csv")
    subset = [d for d in records if d["arm"].startswith(("original","demo-original","query-original"))
              and int(d["mark"])==32]
    assert len(subset)==stamp["rows"]
    for r,new in zip(subset,read(where/"native.csv"),strict=True):
        assert (new["seed"],new["arm"],new["key"])==(r["parent"],r["arm"],r["key"])
        assert new["trace"]==r["trace"] and new["legal"]==r["success"] and new["ticks"]==r["stop"]
    print(len(subset),"complete trajectories with only the 64 original inputs")


def intervals(diffs,draws=24000,seed=643322):
    """Paired crossed bootstrap over students and starts. All six height orders are included."""
    d = np.stack(diffs).astype(float)
    _,u,k = d.shape
    rng = np.random.default_rng(seed)
    a = rng.multinomial(u,np.full(u,1/u),draws)
    b = rng.multinomial(k,np.full(k,1/k),draws)
    stats = np.stack([((a@x)*b).sum(1)/(u*k) for x in d])
    return np.quantile(stats,[1/120,119/120],axis=1)


def pair_stats(cube):
    policies = [np.subtract(cube[a],cube[b],dtype=float) for a,b in PRIMARY]
    bounds = intervals(policies)
    rows = []
    for j,((a,b),change) in enumerate(zip(PRIMARY,policies,strict=True)):
        low,high = 100*bounds[:,j]
        per = change.mean(1)
        rows.append(dict(arm=a,reference=b,difference_pp=100*change.mean(),lower=low,upper=high,
                         better=sum(per>0),same=sum(per==0),worse=sum(per<0),
                         rescued=np.sum(change>0),lost=np.sum(change<0)))
    return rows


def summarize(kind,data):
    _,students,arms,keys,marks = blueprint(kind)
    cells = defaultdict(list)
    for r in data:
        cells[r["arm"],int(r["mark"])].append(r)
    overview,orders,models = [],[],{}
    for (arm,mark),g in cells.items():
        counts = Counter(d["status"] for d in g)
        legal = [int(d["stop"])*.002 for d in g if int(d["success"])]
        def metric(label):
            return np.array([int(d[label]) for d in g])
        assert len(g)==len(keys)*(1 if arm=="Spring" else len(students))
        overview.append(dict(arm=arm,round=mark,steps=int(g[0]["extra"]),starts=len(g),legal=len(legal),
                             success=len(legal)/len(g),prefix=metric("prefix").mean(),
                             touched=(metric("hit")>=0).mean(),fell=(metric("fall")>=0).mean(),
                             legal_s=np.mean(legal) if legal else None,
                             speed_mps=np.mean(24./np.array(legal)) if legal else None,
                             **{f"status_{key}":counts[key] for key in STATUS},
                             sensitive=sum(d["sweep"] in ("overlap","unresolved") for d in g)))
        if mark in (0,marks[-1]):
            models[arm] = metric("success").reshape((-1,len(keys)))
            for group in range(6):
                r = [d for d in g if int(d["key"])%6==group]
                assert len(r)*6==len(g)
                orders.append(dict(arm=arm,order=group,n=len(r),legal=sum(int(d["success"]) for d in r)))
    output = dict(overall=overview,order=orders)
    if kind=="paired":
        output["contrasts"] = pair_stats(models)
        a = models["query-preview"]-models["demo-preview"]
        b = models["query-original"]-models["demo-original"]
        output["interaction"] = [dict(seed=s,query_pp=100*b[i].mean(),
                                     preview_query_pp=100*a[i].mean(),interaction_pp=100*(a[i]-b[i]).mean())
                                 for i,s in enumerate(students)]
    return output


def main(kind,pack,workers):
    out = BASE/kind
    if pack:
        release(pack,kind,out)
    records = check(out,kind)
    native = out/"verdicts"
    if pack:
        repeat(out,kind,records,native,workers)
    verify_repeat(out,records,native)
    tables = summarize(kind,records)
    for k,rows in tables.items():
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/(k+".csv")
            save(f,rows)
            if pack:
                (out/f.name).write_bytes(f.read_bytes())
            assert (out/f.name).read_bytes()==f.read_bytes()
    for r in tables["overall"]:
        if r["round"] in (0,32):
            print(r["arm"],r["legal"],r["starts"])


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("kind",choices=SOURCES)
    a.add_argument("--pack",type=Path)
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    main(args.kind,args.pack,args.workers)
