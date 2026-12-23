"""Compare the two fixed endpoints using the PR #33 independent starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic

from archive_store import artifacts
from refinement.evaluation import check_physics, keys, measure
from tier1.common import read, save, sha, write_csv

AGES={"B":(1536,3072),"A":(1000,3000),"Leap":(300,1000)}


def run(raw,out):
    out.mkdir()
    pairs=[]
    receipts={}
    for study,(old,new) in AGES.items():
        root=raw/f"three-hour-eval-{study.lower()}"
        roster=read(root/"registration.json")
        source=root/"independent.json"
        receipts[study]=sha(source)
        available=read(source)
        by_hash={v["item"]["sha256"]:v["rows"] for v in available}
        for name in roster["jobs"]:
            left,right=[next(i for i in roster["items"] if i["name"]==name and i["age"]==age)
                        for age in (old,new)]
            assert all(sha(Path(i["path"]))==i["sha256"] for i in (left,right))
            pairs.append((study,left,right,by_hash.get(left["sha256"]),by_hash[right["sha256"]]))
    begin=monotonic()
    with ProcessPoolExecutor(4) as pool:
        replays=iter(pool.map(measure,[(study,i,"independent") for study,i,_,old,_ in pairs if old is None]))
        evidence=[]
        for study,left,right,old,new in pairs:
            reused=old is not None
            before=old if reused else next(replays)["rows"]
            check_physics([{"rows":before},{"rows":new}])
            assert set(r["key"] for r in before)==set(keys("independent"))
            evidence.append(dict(study=study,before=left,after=right,reused=reused,
                                 prior_rows=before,extended_rows=new))
    save(out/"raw.json",dict(pairs=evidence,source_receipts=receipts,seconds=monotonic()-begin,
        new_commands=sum(r["commands"] for row in evidence if not row["reused"] for r in row["prior_rows"]),
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


def summarize(pairs):
    study=pairs[0]["study"]
    f="legal" if study=="B" else "survive"
    zipped=[(a,b) for p in pairs for a,b in zip(p["prior_rows"],p["extended_rows"],strict=True)]
    for a,b in zipped:
        assert tuple(a.get(k) for k in ("key","panel","event","start","physics","tape"))==tuple(
                     b.get(k) for k in ("key","panel","event","start","physics","tape"))
    n=len(zipped)
    old=sum(a[f] for a,b in zipped)
    new=sum(b[f] for a,b in zipped)
    return dict(study=study,n=n,prior_finishes=old,extended_finishes=new,delta_pp=100*(new-old)/n,
                gained=sum(not a[f] and b[f] for a,b in zipped),lost=sum(a[f] and not b[f] for a,b in zipped),
                prior_metres=fmean(a["metres"] for a,b in zipped),extended_metres=fmean(b["metres"] for a,b in zipped),
                delta_metres=fmean(b["metres"]-a["metres"] for a,b in zipped))


def publish(source,out):
    evidence=read(source)
    pairs=evidence["pairs"]
    table=[dict(group=p["before"]["name"],**summarize([p])) for p in pairs]
    for study in AGES:
        group=[p for p in pairs if p["study"]==study]
        arms={"B":("wide","wideShort"),"A":("cell0","cell1"),"Leap":("native",)}[study]
        for arm in arms:
            subset=[p for p in group if arm=="native" or arm in p["before"]["name"].split("-")]
            table.append(dict(group=arm+" pooled",**summarize(subset)))
    write_csv(out/"fixed-endpoint-review.csv",table)
    save(out/"fixed-endpoint-review.json",dict(raw_sha256=sha(source),
         sources=evidence["source_receipts"],code=evidence["code"],seconds=evidence["seconds"],
         new_commands=evidence["new_commands"],checkpoints=[dict(study=p["study"],career=p["before"]["name"],
             prior=p["before"]["sha256"],extended=p["after"]["sha256"],reused_prior=p["reused"]) for p in pairs]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("raw",type=Path)
    a=ap.parse_args()
    run(a.raw,artifacts("pr33-fixed-endpoint-review"))
