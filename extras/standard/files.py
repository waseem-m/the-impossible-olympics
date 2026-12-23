"""Read-only sources, deterministic receipts and no-replace local publication."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXTRAS = HERE.parent
WORK = Path(os.getenv("OLYMPICS_WORKSPACE", EXTRAS.parents[1])).resolve()
OUT = Path(os.getenv("STANDARDS_OUT", EXTRAS/"results/standard")).resolve()
SOURCE = WORK/"extras/results"
ACADEMY = WORK/"the-impossible-olympics/extras/results/academy/confirm"
MEM = WORK/"memory-release/extras"
CLINIC = WORK/"hurdle-clinic/extras"
TEACH = WORK/"athlete-teacher/extras"
SPRING = CLINIC/"results/clinic/reconstruct/cadence/long"
LEDGER = EXTRAS/"results/ledger/cost.csv"
SLOT = 32768
PRIOR = 8650752
MID = 12582912
EARLY = 13893632
LATE = 15990784
CHAIN = (("bound/six",2048),("runup/track",1024),("reserve/again",384),
         ("stride/rapid",512),("horizon/fast",128),("cadence/long",1792))
KEYS = tuple(f"{layer}.{name}" for layer in
             ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")
             for name in ("weight","bias"))


def deps():
    # The four sibling experiments have independent frozen releases.
    os.environ["OLYMPICS_CLINIC_EXTRAS"] = str(CLINIC)
    os.environ["OLYMPICS_MEMORY_EXTRAS"] = str(MEM)
    for path in (CLINIC, TEACH, MEM):
        if str(path) not in sys.path:
            sys.path.append(str(path))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def data(path):
    with (gzip.open if path.suffix == ".gz" else open)(path,"rt",newline="") as f:
        return list(csv.DictReader(f))


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def install(path, content):
    """Atomic create, fail on mismatch even when resuming after an interruption."""
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if path.read_bytes()!=content:
            raise FileExistsError(f"Conflicting prior output {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        f.write(content)
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def dump(path,obj):
    install(path,encode(obj))


def table(path,rows):
    rows = iter(rows)
    row = next(rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(row),lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
    writer.writerows(rows)
    content = stream.getvalue().encode()
    if path.suffix == ".gz":
        content = gzip.compress(content,compresslevel=6,mtime=0)
    install(path,content)


def local(path):
    return str(path.relative_to(WORK))


def weight(path):
    import torch
    return torch.load(path,weights_only=True,map_location="cpu")


def mean_shape(w):
    sizes = [tuple(w[k].shape) for k in KEYS]
    h,n = sizes[0]
    assert sizes==[(h,n),(h,),(h,h),(h,),(6,h),(6,)]
    return n,h,sum(w[k].numel() for k in KEYS)
