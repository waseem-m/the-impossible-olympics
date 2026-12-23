"""Portable rivals and a reproducible audit of the pre-challenge choices.

Keep model arrays, learning diagnostics and counterfactual outcomes. Do not ship
pickle objects, optimizer state, replay caches or machine-specific run folders.
"""
from argparse import ArgumentParser
from collections import OrderedDict
import csv
import gzip
import io
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rival import evaluate as ev,game as g,track as t

EVIDENCE = t.BASE/"evidence"
ARCHIVE = EVIDENCE/"practice"
FILES = ("selection.json","clocks.csv","training.csv")
TRIALS = [(mode,rate,seed) for mode in g.MODES for rate in g.RATES for seed in g.SEEDS]
BANKS = (("leg","school"),("leg","practice"),("all","practice"))


def read(file):
    return json.loads(file.read_text())


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def index(data):
    return {f.name:t.sha(f) for f in sorted(data.iterdir()) if f.is_file() and f.name!="receipt.json"}


def table(src,name,split):
    with np.load(src/f"{name}-{split}.npz",allow_pickle=False) as z:
        assert z["runner"]==t.entrant(name)["sha256"] and z["body"]==t.sha(t.WALK_XML)
        assert np.array_equal(z["times"],t.TIMES) and np.array_equal(z["keys"],t.SPLIT[split])
        bank = g.Bank(z["keys"],z["result"],z["sensors"],z["proof"])
        starts = bank.outcomes[:,:,8].astype(bool)
        misses = np.broadcast_to(bank.outcomes[:,-1:,0],starts.shape)
        np.testing.assert_array_equal(bank.outcomes[:,:,0][~starts],misses[~starts])
        assert np.isin(bank.sensors[:,:,5:],[0.,1.]).all()
    return bank


def state_keys(mode,rate,seed):
    return (f"start-{seed}",g.label(mode,rate,seed))


def sources():
    return {path.name:t.sha(path) for path in (
        t.BASE/"PROTOCOL.md",t.BASE/"track.py",t.BASE/"game.py",t.BASE/"collect.py",
        t.BASE/"evaluate.py",t.BASE.parent/"running.py",t.BASE.parent/"walk.py",
        t.BASE.parent/"practice.py",t.BASE.parent/"live/actors.py")}


def pack(folder,dest,control=EVIDENCE):
    lock = read(control/"selection.json")
    assert all(t.sha(t.OUT/folder/f)==t.sha(control/f) for f in FILES)
    dest.mkdir(parents=True,exist_ok=False)
    for file,digest in lock["sources"].items():
        assert t.sha(t.OUT/file)==digest
        copyfile(t.OUT/file,dest/file)
    schema = {}
    settings = {}
    arrays = {}
    logs = io.StringIO()
    writer = None
    for mode,rate,seed in TRIALS:
        label = g.label(mode,rate,seed)
        detail,folder_path = ev.trainer(folder,mode,rate,seed,False)
        local = {k:detail[k] for k in ("model","torch","sb3","source")}
        assert not settings or local==settings
        settings = local
        config = dict(detail["settings"],seed=None,learning_rate=None)
        schema.setdefault("config",config)
        assert schema["config"]==config
        for path,tag in zip(("initial.pt","final.pt"),state_keys(mode,rate,seed),strict=True):
            state = torch.load(folder_path/path,weights_only=True,map_location="cpu")
            schema.setdefault("metadata",state._metadata)
            schema.setdefault("keys",list(state))
            assert state._metadata==schema["metadata"] and list(state)==schema["keys"]
            for key,weight in state.items():
                v = weight.numpy()
                assert v.dtype==np.float32 and np.isfinite(v).all()
                full = tag+"/"+key
                if full in arrays:
                    np.testing.assert_array_equal(arrays[full],v)
                else:
                    arrays[full] = v
        # Keep a portable learning curve. Raw timing logs stay with the private fits.
        for log in rows(folder_path/"progress.csv"):
            fields = dict(fit=label,**{k:v for k,v in log.items() if k!="seconds"})
            if writer is None:
                writer = csv.DictWriter(logs,fieldnames=list(fields),lineterminator="\n")
                writer.writeheader()
            writer.writerow(fields)
    (dest/"curves.csv.gz").write_bytes(gzip.compress(logs.getvalue().encode(),mtime=0))
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    receipt = dict(shared=settings,schema=schema,versions=sources(),files=index(dest),
                   fixed=t.sha(control/"selection.json"),fits=len(TRIALS))
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def inspect(dest=ARCHIVE,control=EVIDENCE):
    report = read(dest/"receipt.json")
    assert report["versions"]==sources() and report["fits"]==len(TRIALS)
    assert report["fixed"]==t.sha(control/"selection.json") and report["files"]==index(dest)
    doc = read(control/"selection.json")
    assert doc["training"]==t.sha(control/"training.csv") and doc["clocks"]==t.sha(control/"clocks.csv")
    assert not doc["tiny"] and doc["protocol"]==t.sha(t.BASE/"PROTOCOL.md")
    assert doc["code"]==t.sha(t.BASE/"evaluate.py")
    assert set(doc["sources"])=={f"{name}-{split}.npz" for name,split in BANKS}
    assert all(t.sha(dest/file)==value for file,value in doc["sources"].items())
    return report,doc


def states(dest=ARCHIVE,control=EVIDENCE):
    receipt,_ = inspect(dest,control)
    schema = receipt["schema"]
    labels = sorted({k for row in TRIALS for k in state_keys(*row)})
    bank = {}
    with np.load(dest/"actors.npz",allow_pickle=False) as src:
        assert len(src.files)==len(labels)*len(schema["keys"])
        for tag in labels:
            state = OrderedDict((key,torch.from_numpy(src[tag+"/"+key])) for key in schema["keys"])
            assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state.values())
            state._metadata = OrderedDict(schema["metadata"])
            bank[tag] = state
    return bank


def rule(seed=7101,mode="state",dest=ARCHIVE,control=EVIDENCE):
    if seed not in g.SEEDS or mode not in g.MODES:
        raise ValueError("Unknown timing policy")
    _,doc = inspect(dest,control)
    return g.StopRule(states(dest,control)[g.label(mode,doc["mode"][mode],seed)])


def unpack(target,dest=ARCHIVE,control=EVIDENCE):
    """Rebuild the inputs of the original grader and the alternative-decision experiment."""
    receipt,doc = inspect(dest,control)
    weights = states(dest,control)
    curves = {}
    with gzip.open(dest/"curves.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            curves.setdefault(r.pop("fit"),[]).append(r)
    assert set(curves)=={g.label(*trial) for trial in TRIALS}
    target.mkdir(parents=True,exist_ok=False)
    grid = target/"grid"
    grid.mkdir()
    for file in doc["sources"]:
        copyfile(dest/file,target/file)
    for file in FILES:
        copyfile(control/file,grid/file)
    for item,experiment in zip(rows(control/"training.csv"),TRIALS,strict=True):
        mode,rate,seed = experiment
        tag = g.label(*experiment)
        assert item["mode"]==mode and float(item["rate"])==rate and int(item["seed"])==seed
        folder = grid/tag
        folder.mkdir()
        plan = dict(receipt["schema"]["config"],seed=seed,learning_rate=rate)
        metadata = dict(item,mode=mode,seed=seed,rate=rate,practice=float(item["practice"]),
                        races=int(item["races"]),decisions=int(item["decisions"]),seconds=float(item["seconds"]),
                        settings=plan,tiny=False,**receipt["shared"])
        assert len(curves[tag])==g.UPDATES and metadata["decisions"]==g.UPDATES*g.BATCH*g.STEPS
        assert metadata["races"]==int(curves[tag][-1]["races"])
        for attr,key in zip(("initial","final"),state_keys(*experiment),strict=True):
            f = folder/(attr+".pt")
            torch.save(weights[key],f)
            if t.sha(f)!=item[attr]:
                raise RuntimeError(f"{tag}/{attr} serialization differs. Use the recorded PyTorch release.")
        (folder/"complete.json").write_text(json.dumps(metadata,indent=2)+"\n")
        ev.export(folder/"progress.csv",curves[tag])
    return grid


def check(dest=ARCHIVE,control=EVIDENCE,rebuild=False):
    _,doc = inspect(dest,control)
    models = states(dest,control)
    for k in g.SEEDS:
        assert float(models[f"start-{k}"]["action_net.bias"][1])==-2.75
    banks = {(n,s):table(dest,n,s) for n,s in BANKS}
    assert sum(len(bank.keys) for bank in banks.values())==1280
    available = rows(control/"clocks.csv")
    for name in t.RUNNERS:
        runner = t.entrant(name)["name"]
        score = banks[name,"practice"].outcomes[:,:,0].mean(0)
        assert doc["best"][name]==int(np.argmin(score))
        targets = [v for v in available if v["runner"]==runner]
        np.testing.assert_allclose([float(v["metres"]) for v in targets],score,atol=1e-12,rtol=0.)
        np.testing.assert_array_equal([float(v["announce"]) for v in targets],t.TIMES/t.HZ)
    practice = banks["leg","practice"]
    rates = {(m,r):[] for m in g.MODES for r in g.RATES}
    for item,trial in zip(rows(control/"training.csv"),TRIALS,strict=True):
        mode,rate,seed = trial
        chosen = g.assign(practice,mode,g.StopRule(models[g.label(*trial)]))
        score = g.point(practice,chosen)[:,0].mean()
        assert float(item["practice"])==score
        rates[mode,rate].append(score)
    for mode in g.MODES:
        chosen = min(g.RATES,key=lambda r:(np.mean(rates[mode,r]),r))
        assert chosen==doc["mode"][mode]
    print("Recomputed 48 practice scores, two rates and two fixed times")
    if rebuild:
        with TemporaryDirectory() as tmp:
            folder = unpack(Path(tmp)/"portable",dest,control)
            for trial in TRIALS:
                ev.trainer(folder,*trial,False)
        print("Matched 96 original PyTorch checkpoint hashes from numeric arrays")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--source",type=Path,default=ARCHIVE)
    p.add_argument("--pack",metavar="RUN_FOLDER")
    p.add_argument("--rebuild",action="store_true")
    p.add_argument("--unpack",type=Path)
    a = p.parse_args()
    if a.pack:
        pack(a.pack,a.source)
    check(a.source,rebuild=a.rebuild)
    if a.unpack:
        unpack(a.unpack,a.source)
