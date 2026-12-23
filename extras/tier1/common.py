"""Portable paths, provenance and immutable receipts for the December running study."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import platform
import shutil
import tempfile

import numpy as np
from archive_store import workspace, artifacts, capacity

HERE = Path(__file__).resolve().parent
EXTRAS = HERE.parent
HOME = workspace()
SEEDS = {"cat": (101, 67112, 67129), "biped": (86201, 86202, 86203)}
HZ = {"cat": 20, "biped": 125}
LAWS = ("earth", "moon", "ice", "leg")
EVENTS = LAWS + ("to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")
LEVELS = (.25, .05, .35)
GRID = tuple(range(3, 12))
CORE = ("T1", "T5", "T6")
FORK = ("random", "T8")


def root():
    return artifacts("tier1-v1")


def historical():
    return Path(os.environ.get("OLYMPICS_HISTORICAL", HOME))


def uri(name):
    return Path(historical(), "finals/evidence/endurance", name)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def of_state(state):
    return hashlib.sha256(b"".join(v.numpy().tobytes() for v in state.values())).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def versions():
    import torch
    import mujoco
    import stable_baselines3 as sb
    import gymnasium
    return dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                gymnasium=gymnasium.__version__, mujoco=mujoco.__version__, sb3=sb.__version__)


def source(*names):
    return {n: sha(EXTRAS/n) for n in names}


def safe_write(path, writer, replace=False):
    """Do not publish interrupted artifacts. Queue holds the sole writer lock per run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def save(path, obj, replace=False):
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    safe_write(path, lambda f: f.write(data.encode()), replace)


def write_csv(path, data):
    import io
    buf = io.StringIO()
    records = iter(data)
    first = next(records)
    out = csv.DictWriter(buf, fieldnames=list(first), lineterminator="\n")
    out.writeheader()
    out.writerow(first)
    out.writerows(records)
    safe_write(path, lambda f: f.write(buf.getvalue().encode()))


def store_state(path, state):
    import torch
    safe_write(path, lambda f: torch.save(state, f))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert of_state(loaded) == of_state(state)
    return sha(path)


def check_space():
    capacity(root(), expected=1 << 28)
    if shutil.disk_usage(HOME).free < 6 << 30:
        raise OSError("Linux scratch space is low")
