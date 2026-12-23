"""Long careers. Assert the complete cost and all shared prefixes before retesting."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.environment import HOME, LESSONS
from academy.examine import examine
from academy.train import SLOT, sha
from memory import capacity, longer, baselines, train, records
from memory.longer import ALL, DOUBLE, REGULAR, TEACH, WIDTH, UPDATES, STEPS, REMIND
from running import WALK_XML

CLOCK = Path(__file__).parent / "evidence/allocation.json"
PUBLIC = Path(__file__).parent / "evidence/length"
STOCK = ("direct","progressive",*REGULAR)


def read(path):
    return json.loads(path.read_text())


def seeds(file=CLOCK):
    return capacity.check(read(file))


def receipt(folder, arm, seed):
    data, cfg = read(folder/"complete.json"),read(folder/"setup.json")
    assert cfg["code"] == sha(Path(longer.__file__))
    assert data["setup"] == sha(folder/"setup.json") and data["log"] == sha(folder/"progress.csv")
    assert cfg["learner"] == sha(Path(train.__file__)) and cfg["baselines"] == sha(Path(baselines.__file__))
    assert cfg["xml"] == sha(WALK_XML) and all(sha(HOME/k) == v for k,v in cfg["academy"].items())
    assert cfg["arm"] == arm and cfg["seed"] == seed and cfg["padded"]
    assert cfg["weight"] == 30.*(arm in TEACH)
    assert cfg["order"] == longer.plan(arm) and cfg["settings"] == train.model_kwargs(seed)[0]
    assert data["counts"] == {k:cfg["order"].count(k)*SLOT for k in LESSONS}
    assert data["steps"] == WIDTH*SLOT and data["optimizer"] == WIDTH*UPDATES*STEPS
    assert data["reads"] == (WIDTH-12)*UPDATES*STEPS*REMIND
    assert set(map(int,data["marks"])) == longer.saves(arm)
    for s,stamp in data["marks"].items():
        assert sha(folder/(s+".pt")) == stamp
    bank = torch.load(folder/"states.pt",weights_only=True,map_location="cpu")
    assert tuple(bank.shape)==(8192,64) and torch.isfinite(bank).all()
    assert sha256(bank.numpy().tobytes()).hexdigest() == data["bank"]
    assert (bank[:,18] == int(arm in DOUBLE+REGULAR)).all()
    metrics = []
    with (folder/"progress.csv").open() as f:
        entries = list(csv.DictReader(f))
    assert len(entries) == WIDTH*UPDATES
    for i,r in enumerate(entries,1):
        assert int(r["update"])==i and r["skill"]==cfg["order"][(i-1)//UPDATES]
        assert float(r["lr"]) == train.rate(1-i/(WIDTH*UPDATES))
    fields = ("std","saturation","reward","kl","clip","anchor","norm")
    x = np.asarray([[float(r[k]) for k in fields] for r in entries])
    assert np.isfinite(x).all()
    for u in range(1,257):
        lo,hi = (u-1)*3*UPDATES,u*3*UPDATES
        metrics.append(dict(seed=seed,arm=arm,unit=u,lesson=entries[lo]["skill"],
                            lr=float(entries[hi-1]["lr"]),**dict(zip(fields,x[lo:hi].mean(axis=0))),
                            **{k:sum(int(r[k]) for r in entries[lo:hi]) for k in ("episodes","falls","hits")}))
    return data,metrics


def check_block(batch):
    assert set(batch)==set(ALL)
    for k in ("reads","optimizer","steps","draws"):
        assert len({d[k] for d in batch.values()})==1
    assert len({d["marks"]["0"] for d in batch.values()})==1
    assert len({batch[a]["marks"]["12"] for a in REGULAR+DOUBLE})==1
    for duo in (REGULAR,DOUBLE):
        for k in ("counts","bank","teacher"):
            assert batch[duo[0]][k] == batch[duo[1]][k]
    assert batch["extended"]["marks"]["24"]==batch["extended-coach"]["marks"]["24"]
    for a,r in batch.items():
        assert r["steps"]==sum(r["counts"].values())==WIDTH*SLOT
        assert r["counts"]["race"]==(256-longer.preparation(a))*3*SLOT
        assert r["optimizer"]==688128


def unchanged_slots(arm, seed):
    """Prefix through the first change of lesson or annealing, whichever is earlier."""
    short = baselines.schedule(arm, seed) if arm in baselines.ADDED else train.curriculum(arm, seed)[0]
    boundary = next((i for i, (x, y) in enumerate(zip(short, longer.plan(arm))) if x != y), len(short))
    return min(192, boundary)


def prove(source, seed):
    block = {}
    costs = []
    for a in ALL:
        folder = source/f"long/{a}-{seed}"
        data,bins = receipt(folder,a,seed)
        block[a] = data
        costs.extend(bins)
        if a in STOCK:
            old = "study" if a in REGULAR else "field"
            original = source/old/f"{a}-{seed}"
            common = unchanged_slots(a,seed)
            assert common == (96 if a=="progressive" else 192)
            assert all(sha(original/(mark+".pt"))==digest for mark,digest in data["marks"].items()
                       if int(mark)<=common and (original/(mark+".pt")).exists())
            assert sha(original/f"{common}.pt")==data["marks"][str(common)]
    check_block(block)
    return block,costs


def one(job):
    seed, arm, slot, path, task, key = job
    # The old examiner gates the interpolation test on u=128. Request that same
    # diagnostic at every race age, then report the true age in the data row.
    item = examine((path,arm,128 if task=="race" else slot//3,task,key))
    item["unit"] = slot//3
    assert bool(item["sweep"]) == (task=="race" and bool(item["success"]))
    return dict(seed=seed,**item)


def menu(seq):
    for s in seq:
        for a in ALL:
            for (slot,task),keys in sorted(longer.tests(a).items()):
                for key in keys:
                    yield s,a,slot,task,key


def grade(source, dest, seq, workers):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        for s in seq:
            batch,metrics = prove(source,s)
            jobs = [(s,a,k,source/f"long/{a}-{s}/{k}.pt",t,key)
                    for _,a,k,t,key in menu((s,))]
            rows = list(pool.imap(one,jobs,chunksize=6))
            save(dest/f"{s}.csv",rows)
            save(dest/f"{s}-practice.csv",metrics)
            (dest/f"{s}.json").write_text(json.dumps(batch,indent=2)+"\n")
            print("graded",s,len(rows),round(monotonic()-start,1),flush=True)


def pack(source, dest, seq):
    path = source/"long/grades"
    audits = []
    for s in seq:
        block = read(path/f"{s}.json")
        check_block(block)
        for a in ALL:
            assert block[a] == read(source/f"long/{a}-{s}/complete.json")
        audits.append(dict(seed=s,arms=block))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"audits.json").write_text(json.dumps(audits,indent=2)+"\n")
    check = read(source/"long-check/parity.json")
    assert check["extended"]["marks"]["25"] == check["stock"]["marks"]["25"]
    assert check["extended-coach"]["marks"]["25"] != check["stock"]["marks"]["25"]
    (dest/"parity.json").write_text(json.dumps(check,indent=2)+"\n")
    records.combine((path/f"{s}.csv" for s in seq),dest/"exams.csv.gz")
    records.combine((path/f"{s}-practice.csv" for s in seq),dest/"practice.csv.gz")
    manifest = dict(seeds=seq, code=sha(Path(longer.__file__)),allocation=sha(CLOCK),
                    files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pack",action="store_true")
    p.add_argument("--workers",type=int,default=10)
    a = p.parse_args()
    if a.pack:
        pack(a.root,PUBLIC,seeds())
    else:
        grade(a.root,a.root/"long/grades",seeds(),a.workers)
