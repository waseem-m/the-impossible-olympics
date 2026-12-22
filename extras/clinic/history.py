"""Rebuild the cost-matched historical comparison with all failures and tied leaders."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from academy.analysis import save
from academy.export import KEYS,SHAPES,fingerprint
from academy.train import sha
from clinic import benchmark as b,budget as g,lineage as h,visitor_audit as v

HERE = Path(__file__).parent
OUTPUT = HERE/"evidence/budget"
EXTRA = tuple(sorted((*h.CHECKS,h.RID)))
COMMON = ("key","skill","success","status","stop","finish","metres","fall","hit","rest","jumps",
          "prefix","peak","apex","off","land","supports","leads","late","exposed","sweep","mm","trace")


def read(p):
    return json.loads(p.read_text())


def same(p,rows):
    with TemporaryDirectory() as tmp:
        match = Path(tmp)/"repeat.csv"
        save(match,rows)
        assert p.read_bytes()==match.read_bytes(),p


def compressed(p,rows):
    with TemporaryDirectory() as tmp:
        f = Path(tmp)/"data.csv"
        save(f,rows)
        with p.open("xb") as out:
            out.write(gzip.compress(f.read_bytes(),mtime=0))


def data(p):
    with gzip.open(p,"rt") as f:
        return list(csv.DictReader(f))


def check_start(r):
    assert r["skill"]=="race" and 0<int(r["stop"])<=6000
    ok = int(r["success"])
    assert ok==bool(r["finish"])==bool(r["sweep"])==(r["status"]=="pass")
    assert 0<=int(r["prefix"])<=int(r["jumps"])<=3 and len(bytes.fromhex(r["trace"]))==32
    if ok:
        assert int(r["prefix"])==3 and int(r["hit"])==int(r["fall"])==-1
        assert r["sweep"] in ("separated","overlap") and int(r["stop"])==int(r["finish"])


def graduates(rows):
    totals = b.summary(rows)
    assert len(totals)==len(b.ARMS)*len(b.SEEDS)==112
    index = {(z["arm"],z["seed"]):z for z in totals}
    assert set(index)==set(b.historical())
    for i,t in enumerate(totals):
        batch = rows[i*144:(i+1)*144]
        assert all((r["source"],int(r["parent"]),r["arm"],int(r["slot"]))==
                   (t["arm"],t["seed"],"graduate",384) for r in batch)
        t.update(g.aggregate(batch))
    return totals


def school(rows):
    table = []
    for arm in b.ARMS:
        block = [t for t in rows if t["arm"]==arm]
        assert len(block)==16
        table.append(dict(arm=arm,champions=" ".join(str(t["seed"]) for t in block if t["prior_best"]),
                          graduates=len(block),starts=144*len(block),passes=sum(t["all144"] for t in block),
                          median=np.median([t["all144"] for t in block]),
                          any_pass=sum(t["all144"]>0 for t in block),best=max(t["all144"] for t in block),
                          sensitive=sum(t["sensitive"] for t in block)))
    return table


def spring1280():
    rows = [r for name in ("trials","fresh") for r in v.read(v.PUBLIC/f"{name}.csv")
            if (r["visitor"],r["denominator"],r["masked"])==("Spring","12","none")]
    assert tuple(int(r["key"]) for r in rows)==b.STARTS
    return rows


def check_legacy(root,dest):
    out = []
    for name,want in (("leaders",True),("others",False)):
        digest = v.read(root/name/"summary.csv")
        part = [r for z in digest for r in v.read(root/name/f"{z['arm']}-{z['seed']}.csv")]
        table = b.summary(part)
        assert all(t["prior_best"]==want for t in table)
        same(root/name/"summary.csv",table)
        out.extend(part)
    totals = graduates(out)
    save(dest/"graduates.csv",totals)
    save(dest/"schedules.csv",school(totals))
    compressed(dest/"graduation.csv.gz",out)
    return out


def early(rows,meta):
    expected = []
    for a,item in g.earlier().items():
        seed,unit = item["seed"],item["unit"]
        batch = [r for r in rows if r["source"]==a]
        assert len(batch)==168 and all((int(r["parent"]),r["arm"],int(r["slot"]))==
                                       (seed,"earlier",unit*3) for r in batch)
        for r,y in zip(batch[:24],g.evidence(a,seed,unit),strict=True):
            assert all(int(r[k])==int(y[k]) for k in ("key","success","stop","hit","fall","prefix","jumps"))
        record = meta[a]
        assert record["seed"]==seed and record["unit"]==unit
        expected.append(dict(**item,sha=record["source"],mean=record["mean"],**g.aggregate(batch[24:])))
    return expected


def specialist(rows,meta):
    expected = []
    for i in EXTRA:
        batch = [r for r in rows if int(r["check"])==i]
        decisions = h.PRIOR+i*h.DELTA
        assert all(int(r["decisions"])==decisions for r in batch)
        expected.append(dict(check=i,decisions=decisions,sha=meta[str(i)]["source"],**g.aggregate(batch)))
        if i==1280:
            for reference,test in zip(spring1280(),batch,strict=True):
                assert all(reference[k]==test[k] for k in (*COMMON,"actions"))
    return expected


def pack(root,source,school_root,dest):
    dest.mkdir(parents=True,exist_ok=False)
    check_legacy(root,dest)
    old,_ = h.provenance(source)
    new = root/"reconstruct/cadence/long"
    proof = json.loads(json.dumps(h.compare(old,new)))
    assert proof==read(root/"reconstruct/lineage.json")
    v.check(v.PUBLIC)
    actors,meta = {},{}
    def store(label,path,**info):
        w = torch.load(path,weights_only=True,map_location="cpu")
        values = [w[key].numpy() for key in KEYS]
        meta[label] = dict(**info,source=sha(path),mean=fingerprint(values))
        actors.update({f"{label}/{j}":u for j,u in enumerate(values)})
    pupils = []
    for a,choice in g.earlier().items():
        seed,unit = choice["seed"],choice["unit"]
        path = school_root/f"confirm/{a}-{seed}/{3*unit}.pt"
        check = read(school_root/f"confirm-exams/{seed}.json")
        assert sha(path)==check[str(path.relative_to(school_root))]
        store(a,path,seed=seed,unit=unit)
        pupils.extend(v.read(root/f"earlier/{a}.csv"))
    table = early(pupils,meta)
    same(root/"earlier/summary.csv",table)
    save(dest/"selected.csv",table)
    compressed(dest/"earlier.csv.gz",pupils)
    output = []
    for i in EXTRA:
        store(str(i),(new if i==h.RID else old)/f"{i}.pt")
        folder = "near" if i in g.NEAR else ("exact" if i==h.RID else "history")
        rows = spring1280() if i==1280 else v.read(root/f"{folder}/{i}.csv")
        assert all(r["denominator"]=="12" and r["visitor"]=="Spring" and r["masked"]=="none" for r in rows)
        output.extend(dict(check=i,decisions=h.PRIOR+i*h.DELTA,**{k:r[k] for k in (*COMMON,"actions")}) for r in rows)
    table = specialist(output,meta)
    for name,seq in (("near",g.NEAR),("history",g.TRACE),("exact",(h.RID,))):
        same(root/name/"summary.csv",[r for r in table if r["check"] in seq])
    save(dest/"spring.csv",table)
    compressed(dest/"specialist.csv.gz",output)
    with (dest/"means.npz").open("xb") as f:
        np.savez_compressed(f,**actors)
    receipt = dict(raw_check=proof,actors=meta,starts=list(b.STARTS),method=sha(HERE/"BUDGET.md"),
                   files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def restore(dest,folder):
    doc = read(dest/"receipt.json")
    assert tuple(doc["starts"])==b.STARTS and doc["method"]==sha(HERE/"BUDGET.md")
    assert all(sha(dest/name)==value for name,value in doc["files"].items())
    meta = doc["actors"]
    assert set(meta)==set(b.ARMS)|set(map(str,EXTRA))
    proof = doc["raw_check"]
    assert proof["chain"]==h.verify_cost() and proof["steps"]==h.MATCH and proof["round"]==h.RID
    assert proof["reproduction_decisions"]==h.DELTA*1792 and proof["duplicate_rounds"]==1792
    assert proof["snapshots"]=={str(i):meta[str(i)]["source"] for i in h.CHECKS}
    assert proof["policy_at_match"]==meta[str(h.RID)]["source"]
    assert meta["1280"]["source"]==g.walk()["sha256"]
    paths = {}
    with np.load(dest/"means.npz",allow_pickle=False) as z:
        assert len(z.files)==len(meta)*len(KEYS)
        for label,info in meta.items():
            values = [z[f"{label}/{j}"] for j in range(len(KEYS))]
            shapes = SHAPES if label in b.ARMS else ((64,413),*SHAPES[1:])
            assert all(v.shape==size and v.dtype==np.float32 and np.isfinite(v).all()
                       for v,size in zip(values,shapes,strict=True))
            assert fingerprint(values)==info["mean"]
            path = folder/(label+".pt")
            torch.save({k:torch.from_numpy(x) for k,x in zip(KEYS,values,strict=True)},path)
            paths[label] = path.resolve()
    return paths


def audit(dest):
    doc = read(dest/"receipt.json")
    with TemporaryDirectory() as tmp:
        restore(dest,Path(tmp))
    grads = data(dest/"graduation.csv.gz")
    saved = data(dest/"earlier.csv.gz")
    others = data(dest/"specialist.csv.gz")
    assert len(grads)==112*144 and len(saved)==7*168 and len(others)==16*144
    for row in (*grads,*saved,*others):
        check_start(row)
    results = graduates(grads)
    same(dest/"graduates.csv",results)
    same(dest/"schedules.csv",school(results))
    same(dest/"selected.csv",early(saved,doc["actors"]))
    same(dest/"spring.csv",specialist(others,doc["actors"]))
    # A selected checkpoint at graduation must issue the graduate's exact trajectory.
    index = {(v["source"],v["parent"],v["key"]):v for v in grads}
    for v1 in saved:
        if v1["slot"]=="384" and int(v1["key"]) in b.STARTS:
            v2 = index[v1["source"],v1["parent"],v1["key"]]
            assert all(v1[k]==v2[k] for k in COMMON)
    print("Validated",len(grads),len(saved),len(others),"starts and",len(doc["actors"]),"historical controllers")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--pack",type=Path)
    a.add_argument("--source",type=Path)
    a.add_argument("--academy",type=Path)
    a.add_argument("--out",type=Path,default=OUTPUT)
    arg = a.parse_args()
    if arg.pack:
        pack(arg.pack,arg.source,arg.academy,arg.out)
    audit(arg.out)
