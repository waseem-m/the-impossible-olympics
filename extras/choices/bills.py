"""Re-create every matrix in the first study from numerical practice records only."""
from argparse import ArgumentParser
from collections import OrderedDict
import csv
import gzip
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from choices import core as c, lock, outcomes as out, refine
from rival import archive

HOME = out.PUBLIC/"training"
FIXED = out.PUBLIC/"locked"
TRACKS = (80,320)
META = ("receipt.json", "single/receipt.json", "staged.csv", "staged.npz",
        "single/policies.npz", "single/practice.csv")


def pack(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"teaching/single").mkdir(parents=True)
    record = out.load(FIXED/"selection.json")
    assert record["teacher"]==c.sha(source/"candidates/receipt.json")
    for name in META:
        copyfile(source/"candidates"/name, dest/"teaching"/name)
    curves, weights, visits, metadata = [], {}, {}, {}
    plan, _ = archive.inspect()
    schema = plan["schema"]
    for seed in refine.SEEDS:
        root = source/"longer"/str(seed)
        assert c.sha(root/"receipt.json")==record["continued"][str(seed)]
        report = metadata[seed] = out.load(root/"receipt.json")
        assert c.sha(root/"progress.csv")==report["log"]
        assert c.sha(root/"selected.npz")==report["counts"]
        with np.load(root/"selected.npz",allow_pickle=False) as a:
            for step in TRACKS:
                visits[f"{seed}/{step}"] = a[str(step)]
        for i,row in enumerate(refine.read_rows(root/"progress.csv"),1):
            assert int(row["rollouts"])==i and int(row["decisions"])==2048*i
            curves.append(dict(seed=seed,**row))
        for step,item in zip(TRACKS,report["steps"],strict=True):
            f = root/f"{step}.pt"
            assert item["file"]==c.sha(f)
            state = torch.load(f,map_location="cpu",weights_only=True)
            assert list(state)==schema["keys"] and dict(state._metadata)==schema["metadata"]
            for key,v in state.items():
                weights[f"{seed}/{step}/{key}"] = v.numpy()
    (dest/"continued.json").write_text(json.dumps(metadata,indent=2)+"\n")
    with TemporaryDirectory() as td:
        file = Path(td)/"curves.csv"
        refine.write(file,curves)
        (dest/"curves.csv.gz").write_bytes(gzip.compress(file.read_bytes(),mtime=0))
    for name,arrays in (("weights",weights),("visits",visits)):
        with (dest/(name+".npz")).open("xb") as f:
            np.savez_compressed(f,**arrays)


def rebuild(src,root):
    saved = out.load(src/"continued.json")
    schema = archive.inspect()[0]["schema"]
    with gzip.open(src/"curves.csv.gz","rt") as f:
        lines = list(csv.DictReader(f))
    assert len(lines)==len(refine.SEEDS)*TRACKS[-1]
    with np.load(src/"weights.npz",allow_pickle=False) as weights, np.load(src/"visits.npz",allow_pickle=False) as visits:
        for seed in refine.SEEDS:
            item = saved[str(seed)]
            dest = root/str(seed)
            dest.mkdir(parents=True,exist_ok=False)
            (dest/"receipt.json").write_text(json.dumps(item,indent=2)+"\n")
            series = [dict(row) for row in lines if int(row["seed"])==seed]
            assert len(series)==320
            for row in series:
                row.pop("seed")
            refine.write(dest/"progress.csv",series)
            assert c.sha(dest/"progress.csv")==item["log"]
            counts = {}
            for step, check in zip(TRACKS,item["steps"],strict=True):
                count = visits[f"{seed}/{step}"]
                assert count.shape==(768,21) and count.min()>=0
                counts[str(step)] = count
                values = OrderedDict((n,torch.from_numpy(weights[f"{seed}/{step}/{n}"])) for n in schema["keys"])
                values._metadata = OrderedDict(schema["metadata"])
                assert all(w.dtype==torch.float32 and torch.isfinite(w).all() for w in values.values())
                file = dest/f"{step}.pt"
                torch.save(values,file)
                assert c.sha(file)==check["file"], "Use the pinned serialization version"
            assert np.all(counts["320"]>=counts["80"])
            with (dest/"selected.npz").open("xb") as f:
                np.savez_compressed(f,**counts)
            assert c.sha(dest/"selected.npz")==item["counts"]


def audit(src=HOME):
    with TemporaryDirectory() as td:
        folder = Path(td)
        population = folder/"parents"
        archive.unpack(population)
        propagated = folder/"continued"
        rebuild(src,propagated)
        dest = folder/"locked"
        lock.write_lock(population,src/"teaching",propagated,dest,False)
        assert out.load(dest/"selection.json")==out.load(FIXED/"selection.json")
        for name in ("costs.csv", "actors.npz", "practice.csv"):
            assert (dest/name).read_bytes()==(FIXED/name).read_bytes()
    costs = refine.read_rows(FIXED/"costs.csv")
    for method in ("extra80","extra320"):
        rows = [v for v in costs if v["method"]==method]
        assert len(rows)==12
        print(method,"terminal outcomes", sum(int(x["queries"]) for x in rows),
              "mean distinct",np.mean([int(x["distinct"]) for x in rows]))
    spec = out.load(src/"teaching/receipt.json")
    print("Additional PPO CPU seconds",round(sum(float(x["cpu_all"]) for x in rows),1))
    print("Full feedback batch seconds",round(spec["total_seconds"],2),spec["hardware"])
    print("Reconstructed 24 full actor-critic checkpoints and the complete 192-policy selection.")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--pack",type=Path)
    p.add_argument("--out",type=Path,default=HOME)
    a = p.parse_args()
    if a.pack:
        pack(a.pack,a.out)
    audit(a.out)
