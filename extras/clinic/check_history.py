"""Replay compact age-specific policies, including every interpolation-sensitive pass."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

from academy.analysis import save
from academy.exam import trial
from academy.examine import safety
from academy.projection import Students,digest
from academy.train import sha
from academy.umpire import rebuild
from clinic import history as h

HERE = Path(__file__).parent
TARGET = HERE/"evidence/budget-check"
FIELDS = ("key","status","success","stop","prefix","hit","fall","trace","sweep")


def play(job):
    source,label,model,key = job
    start = process_time()
    if source=="spring":
        info = dict(h.g.walk(),file=str(model))
        result = h.v.native((info,12,"none",key))
        data = {f:result[f] for f in (*FIELDS,"actions")}
    else:
        row,bars,e = trial(model,"race",key)
        poses = e.trace[:row["stop"]+1]
        native = rebuild(e,poses)
        assert [(b["jump"],b["hit"]>=0) for b in bars]==[(b["jump"],b["hit"]>=0) for b in native]
        row["trace"] = digest(poses)
        row["sweep"] = safety(e,poses,bars)[0] if row["success"] else ""
        data = dict(actions="",**{f:row[f] for f in FIELDS})
    return dict(source=source,actor=label,**data),process_time()-start


def roster(folder,every,legacy):
    for row in h.data(folder/"graduation.csv.gz"):
        key = int(row["key"])
        if every or key==h.b.STARTS[0] or row["sweep"]=="overlap":
            yield "graduate",f"{row['source']}-{row['parent']}",row
    if legacy:
        return
    for row in h.data(folder/"earlier.csv.gz"):
        key = int(row["key"])
        if every or key==h.b.STARTS[0] or row["sweep"]=="overlap":
            yield "selected",row["source"],row
    for row in h.data(folder/"specialist.csv.gz"):
        key = int(row["key"])
        if every or key in (h.b.STARTS[0],h.b.STARTS[48]) or row["sweep"]=="overlap":
            yield "spring",row["check"],row


def verify(folder,output):
    note = h.read(output/"receipt.json")
    assert note["source"]==sha(Path(__file__)) and note["audited"]==sha(output/"scores.csv")
    expected = list(roster(folder,note["every"],note["legacy"]))
    assert note["count"]==len(expected)
    for (source,label,target),new in zip(expected,h.v.read(output/"scores.csv"),strict=True):
        assert (new["source"],new["actor"])==(source,label)
        assert all(target[k]==new[k] for k in FIELDS)
        if source=="spring":
            assert new["actions"]==target["actions"]
    print("Rebuilt",len(expected),"with native contact and flight checks")


def check(folder,output,workers,every,legacy):
    start = monotonic()
    output.mkdir(parents=True,exist_ok=False)
    if not legacy:
        h.audit(folder)
    with TemporaryDirectory() as temp:
        here = Path(temp)
        actors = {} if legacy else h.restore(folder,here)
        for seed in h.b.SEEDS:
            with Students(seed=seed) as group:
                for strategy in h.b.ARMS:
                    model,receipt = group.source(strategy,128)
                    assert receipt["decisions"]==h.h.MATCH
                    new = here/f"{strategy}-{seed}.pt"
                    new.write_bytes(model.read_bytes())
                    actors[new.stem] = new
        jobs = [(source,label,actors[label],int(row["key"])) for source,label,row in roster(folder,every,legacy)]
        cpu,rows = 0.,[]
        with get_context("fork").Pool(workers) as pool:
            for i,(row,cost) in enumerate(pool.imap(play,jobs,chunksize=2),1):
                cpu += cost
                rows.append(row)
                if i%100==0 or i==len(jobs):
                    print(i,len(jobs),round(monotonic()-start,2),flush=True)
    save(output/"scores.csv",rows)
    note = dict(count=len(rows),seconds=monotonic()-start,cpu=cpu,source=sha(Path(__file__)),
                audited=sha(output/"scores.csv"),every=every,legacy=legacy)
    (output/"receipt.json").write_text(json.dumps(note,indent=2)+"\n")
    verify(folder,output)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--src",type=Path,default=h.OUTPUT)
    p.add_argument("--out",type=Path,default=TARGET)
    p.add_argument("--legacy",action="store_true")
    p.add_argument("--every",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--run",action="store_true")
    a = p.parse_args()
    if a.run:
        check(a.src,a.out,a.workers,a.every,a.legacy)
    else:
        verify(a.src,a.out)
