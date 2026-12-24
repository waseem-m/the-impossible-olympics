"""Confirm a fixed runner and two Cat candidates on a new panel after finalist selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import subprocess

from archive_store import artifacts
from overnight.finalists import result,score
from tier1.common import read,save,sha,stamp,write_csv

KEYS=range(98601000,98601192)
REFERENCES={"earth":{"length/usual0/4096","Leap","memory.progressive.4114@384"},
            "cat":{"cat-running 67112-T6"}}
STUDIES={"earth":{"joint-target","pace-long-v2"},"cat":{"cat-v3","cat-timing"}}


def main(workers):
    prior=artifacts("overnight-finalists-v2")
    out=artifacts("overnight-confirm",expected=256<<20)
    out.mkdir()
    clock=monotonic()
    roster=[r for r in read(prior/"registration.json")["players"] if r["category"] in REFERENCES and
            (r["study"] in STUDIES[r["category"]] or
             r["study"]=="frozen" and r["name"] in REFERENCES[r["category"]])]
    save(out/"registration.json",dict(keys=list(KEYS),roster=roster,source=sha(prior/"registration.json"),
         outcome_panel_used_for_nomination=sha(prior/"independent.csv"),started=stamp(),
         purpose="New independent starts for fixed-policy confirmation after looking at the earlier finalist panel.",
         fastest_runner_rule="Compare both frozen speed references. Target >=3% distance advantage with a "
                             "95% paired distance interval above zero and <=3 pp loss versus frozen Leap's 20s finish.",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    blocks=len(KEYS)//24
    with ProcessPoolExecutor(workers) as pool:
        traces=list(pool.map(score,[(r,KEYS[i:i+24]) for r in roster for i in range(0,len(KEYS),24)]))
    raw=[]
    for i,r in enumerate(roster):
        pieces=traces[i*blocks:(i+1)*blocks]
        assert len(pieces)==blocks and all(g["item"]==r for g in pieces)
        raw.append(dict(item=r,rows=[s for g in pieces for s in g["rows"]],seconds=sum(g["seconds"] for g in pieces)))
    save(out/"independent.json",raw)
    summary=result(raw)
    write_csv(out/"independent.csv",summary)
    frozen=next(r for r in raw if r["item"]["name"]=="memory.progressive.4114@384")
    from overnight.finalists import interval
    x=frozen["rows"]
    additional=[]
    for r in raw:
        if r["item"]["category"]!="earth" or r["item"]["study"]=="frozen":
            continue
        y=r["rows"]
        assert all((a["key"],a["physics"])==(b["key"],b["physics"]) for a,b in zip(x,y))
        d,lo,hi=interval([a["metres"] for a in y],[b["metres"] for b in x])
        additional.append(dict(name=r["item"]["name"],study=r["item"]["study"],distance_delta=d,low=lo,high=hi))
    write_csv(out/"alternate-speed-reference.csv",additional)
    save(out/"complete.json",dict(athletes=len(roster),commands=sum(r["commands"] for r in summary),
                               seconds=monotonic()-clock,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    main(a.workers)
