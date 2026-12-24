"""Match old and new mandatory endpoints on the same starts within each long study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
from time import monotonic
import subprocess

from archive_store import artifacts
from overnight import bench, pace
from tier1.common import read,save,sha,stamp,write_csv


def pair(old,new,name,panel,legal):
    assert len(old)==len(new) and all(
        (x["key"],x["start"],x.get("physics"))==(y["key"],y["start"],y.get("physics"))
        for x,y in zip(old,new))
    common=[(x,y) for x,y in zip(old,new) if x[legal] and y[legal]]
    return dict(name=name,panel=panel,n=len(old),old_finishes=sum(x[legal] for x in old),
                new_finishes=sum(y[legal] for y in new),
                gained=sum(y[legal] and not x[legal] for x,y in zip(old,new)),
                lost=sum(x[legal] and not y[legal] for x,y in zip(old,new)),
                delta_m=fmean(y["metres"]-x["metres"] for x,y in zip(old,new)),
                joint=len(common),shared_finish_delta_s=fmean(y["time"]-x["time"] for x,y in common)
                    if legal=="legal" and common else None)


def gae(out,pool):
    root=artifacts("overnight-eval-gae-long")
    reg=read(root/"registration.json")
    cached={(g["item"]["name"],g["item"]["age"]):g for g in read(root/"independent.json")}
    dev=read(root/"development.json")
    to_score=[g["item"] for g in dev if g["item"]["age"]==3072 and (g["item"]["name"],3072) not in cached]
    new_scores=list(pool.map(bench.score,[(i,reg["independent"],True) for i in to_score]))
    save(out/"gae-new-scores.json",new_scores)
    cached.update({(g["item"]["name"],3072):g for g in new_scores})
    results=[]
    for name in reg["roster"]:
        a,b=[cached[name,time] for time in (3072,4096)]
        for panel in (*bench.PANELS,"pooled"):
            x,y=[[r for r in g["rows"] if panel=="pooled" or r["panel"]==panel] for g in (a,b)]
            results.append(dict(**pair(x,y,name,panel,"legal"),earlier_checkpoint=a["item"]["sha256"],
                                later_checkpoint=b["item"]["sha256"]))
    write_csv(out/"gae.csv",results)
    return sum(x["commands"] for g in new_scores for x in g["rows"])


def racing(out,pool):
    a=artifacts("overnight-pace")
    b=artifacts("overnight-pace-long-v2")
    target=read(b/"independent.json")
    jobs=[]
    for item in read(a/"registration.json")["jobs"]:
        s,v=item["seed"],item["variant"]
        # Use the later scorer's physics receipt on both branches. The older run's
        # files and training choices remain intact.
        old=b/f"{s}-{v}/age-1000/policy.pt"
        new=b/f"{s}-{v}/age-2000/policy.pt"
        assert read(b/f"{s}-{v}/resume-validation.json")["exact"]
        assert all(p.is_file() for p in (old,new))
        jobs.append((item["record"],str(s),v,1000,old,read(b/"registration.json")["independent"]))
    earlier=list(pool.map(pace.score,jobs))
    save(out/"pace-new-scores.json",earlier)
    items={(g["name"],g["variant"]):g for g in target if g["age"]==2000}
    data=[]
    for g in earlier:
        p=items[g["name"],g["variant"]]
        # Earlier pace scoring did not yet attach a body fingerprint on this release.
        # The initial q/v and reset key are checked explicitly.
        select=lambda z:[{k:v for k,v in row.items() if k!="physics"} for row in z["rows"]]
        data.append(dict(**pair(select(g),select(p),g["name"]+"-"+g["variant"],"earth","survive"),
                    earlier_checkpoint=g["checkpoint"],later_checkpoint=p["checkpoint"]))
    write_csv(out/"pace.csv",data)
    return sum(x["commands"] for g in earlier for x in g["rows"])


def main(workers):
    root=artifacts("overnight-endpoint-bridge",expected=128<<20)
    root.mkdir()
    clock=monotonic()
    inputs={k:sha(artifacts("overnight-"+k,"independent.json")) for k in ("eval-gae-long","pace-long-v2")}
    save(root/"registration.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],
             text=True).strip(),inputs=inputs,started=stamp(),bridge="Rescore only missing earlier mandatory endpoints."))
    with ProcessPoolExecutor(workers) as pool:
        a=gae(root,pool)
        b=racing(root,pool)
    save(root/"complete.json",dict(gae_new_eval_commands=a,pace_new_eval_commands=b,
                                  seconds=monotonic()-clock,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    main(a.workers)
