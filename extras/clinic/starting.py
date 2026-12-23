"""Challenge the value of Academy pretraining with two matched entry points to Questions."""
from argparse import ArgumentParser
from contextlib import contextmanager
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.environment import HOME
from academy.export import params,KEYS,fingerprint
from academy.projection import Students
from academy.train import sha
from clinic import adviser as ad,compare as c,replicate as audit,sight,pairs

BASE = Path(__file__).resolve().parent
INITS = BASE/"evidence/entry"
PILOT = "adviser"
FULL = "paired"
GROUPS = {PILOT:ad.PARENTS,FULL:pairs.PEERS}
TIMES = ad.MARKS
OTHERS = ("fresh","direct")
ORIGINAL = "academy"
ARM = "query-original"
PRIOR = 12582912
CAP = 262144


def ledger(seed):
    rows = [r for r in c.table(HOME/"evidence/confirm-ledger.csv") if int(r["seed"])==seed]
    assert len(rows)==7 and len({r["initial"] for r in rows})==1
    assert all(int(r["decisions"])==PRIOR for r in rows)
    return rows[0]["initial"]


def package(source,dest):
    dest.mkdir(parents=True,exist_ok=False)
    arrays = {}
    rows = []
    for seed in (*ad.PARENTS,*pairs.PEERS):
        path = source/f"confirm/academy-{seed}/0.pt"
        assert sha(path)==ledger(seed)==sha(source/f"confirm/direct-{seed}/0.pt")
        w = params(path,str(seed))
        rows.append(dict(seed=seed,initial=ledger(seed),mean=fingerprint(w.values())))
        arrays.update(w)
    assert tuple(sight.KEYS)==KEYS
    with (dest/"random.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    save(dest/"seeds.csv",rows)


@contextmanager
def parent(which,seed):
    if which in (ORIGINAL,"direct"):
        with Students(seed=seed) as group:
            path,proof = group.source(which,128)
            assert proof["decisions"]==PRIOR
            yield path,proof
        return
    assert which=="fresh"
    row, = [d for d in c.table(INITS/"seeds.csv") if int(d["seed"])==seed]
    with np.load(INITS/"random.npz",allow_pickle=False) as z:
        w = {k:torch.from_numpy(z[f"{seed}/{k}"]) for k in KEYS}
    assert fingerprint(t.numpy() for t in w.values())==row["mean"]
    assert row["initial"]==ledger(seed)
    proof = dict(arm=which,seed=seed,unit=0,decisions=0,source_sha256=row["initial"],mean_sha256=row["mean"])
    with TemporaryDirectory() as folder:
        path = Path(folder)/"random.pt"
        torch.save(w,path)
        yield path,proof


def teach(job):
    root,which,seed,marks = job
    started,cpu = monotonic(),process_time()
    folder = root/ad.name(which,seed,ARM)
    folder.mkdir(parents=True,exist_ok=False)
    cfg = sight.visitor()
    assert sha(ad.CLASSROOM/cfg["file"])==cfg["sha256"]
    teacher = ad.actor(ad.CLASSROOM/cfg["file"])
    method,mode = ad.CONDITIONS[ARM]
    assert (method,mode)==("query","original")
    with parent(which,seed) as (path,proof):
        weights = ad.pupil(path,proof)
    ad.export(weights,folder,0)
    gen = np.random.default_rng([147889,seed])
    opt = torch.optim.Adam(weights.values(),lr=ad.rate(1),eps=1e-5)
    x = torch.empty((marks[-1]*ad.ROWS,sight.WIDTH))
    y = torch.empty((len(x),6))
    setup = dict(arm=ARM,parent=seed,source=which,method=method,mode=mode,marks=marks,
                 inputs=sight.WIDTH,proof=proof,teacher=cfg["sha256"],hashes=ad.files(),
                 torch=torch.__version__,numpy=np.__version__,mujoco=ad.mujoco.__version__,
                 wrapper=sha(Path(__file__)),design=sha(BASE/"HEAD_START.md"))
    (folder/"setup.json").write_text(json.dumps(setup,indent=2)+"\n")
    with (folder/"progress.csv").open("x") as f:
        log = csv.writer(f,lineterminator="\n")
        log.writerow("round seconds rate teacher_p teacher_actions starts falls arrivals hits "
                     "labels mse norm samples".split())
        for k in range(1,marks[-1]+1):
            portion = ad.mix(method,k)
            labels = ad.collect(weights,mode,teacher,seed,k,portion,ad.take(x,k).numpy(),ad.take(y,k).numpy())
            end = k*ad.ROWS
            opt_log = ad.learn(weights,opt,x[:end],y[:end],gen,k)
            log.writerow([k,round(monotonic()-started,3),ad.rate(k),portion,*labels,*opt_log])
            f.flush()
            if k in marks:
                ad.export(weights,folder,k)
                print(folder.name,k,labels[1:5],round(opt_log[0],6),flush=True)
    assert all(int(s["step"])==marks[-1]*ad.STEPS for s in opt.state.values()) and len(opt.state)==6
    assert not torch.count_nonzero(weights[sight.FIRST][:,64:])
    receipt = dict(steps=len(x),queries=len(x),optimizer=marks[-1]*ad.STEPS,
                   cpu=process_time()-cpu,seconds=monotonic()-started,setup=sha(folder/"setup.json"),
                   log=sha(folder/"progress.csv"),marks={m:sha(folder/f"{m}.pt") for m in marks})
    (folder/"complete.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return folder.name,receipt["cpu"]


def exam_keys(kind):
    return pairs.STARTS if kind==FULL else audit.ap.STARTS


def check(folder,which,seed,kind,marks=TIMES):
    with parent(which,seed) as (path,proof):
        record,log = c.check_fit(folder,"adviser",ARM,path,proof,marks,exam_keys(kind))
    if which!=ORIGINAL:
        assert record["wrapper"]==sha(Path(__file__)) and record["design"]==sha(BASE/"HEAD_START.md")
    return record,log


def location(root,kind,which,seed):
    return root/(kind if which==ORIGINAL else "entry-"+kind)/ad.name(which,seed,ARM)


def equality(root,dest):
    """Repeat four rounds of the old pilot independently of initial training weights."""
    marks = (0,4)
    s = ad.PARENTS[0]
    source = location(root,PILOT,ORIGINAL,s)
    copy = dest/ad.name(ORIGINAL,s,ARM)
    a,first = check(source,ORIGINAL,s,PILOT)
    b,second = check(copy,ORIGINAL,s,PILOT,marks)
    for old,new in zip(first[:4],second,strict=True):
        for k in old:
            if k!="seconds":
                assert old[k]==new[k],k
    assert all(a["snapshots"][str(k)]==b["snapshots"][str(k)] for k in marks)
    assert b["wrapper"]==sha(Path(__file__)) and b["design"]==sha(BASE/"HEAD_START.md")
    print("Matched 32,768 labels, all samples, training diagnostics and both actor hashes")
    return b


def execute(root,kind,workers):
    equality(root,root/"entry-check")
    requests = []
    for s in GROUPS[kind]:
        for source in OTHERS:
            folder = location(root,kind,source,s)
            if (folder/"complete.json").exists():
                check(folder,source,s,kind)
            elif folder.exists():
                raise RuntimeError(f"Preserve unfinished work separately before retrying {folder}")
            else:
                requests.append((folder.parent,source,s,TIMES))
    with get_context("fork").Pool(workers) as pool:
        for name,elapsed in pool.imap_unordered(teach,requests):
            print("finished",name,round(elapsed,1),flush=True)


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("task",choices=("origins","parity",PILOT,FULL))
    a.add_argument("root",type=Path)
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    if args.task=="origins":
        package(args.root,INITS)
        for seed in (*ad.PARENTS,*pairs.PEERS):
            with parent("fresh",seed):
                pass
        print("14 exact initializations checked")
    elif args.task=="parity":
        dest = args.root/"entry-check"
        teach((dest,ORIGINAL,ad.PARENTS[0],(0,4)))
        print(equality(args.root,dest)["snapshots"])
    else:
        execute(args.root,args.task,args.workers)
