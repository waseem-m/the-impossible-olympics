"""Study definitions. Generate immutable manifests without evaluating any test motion."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
LOCK = ROOT / "design" / "lock.json"
CAMPS = ("Blitz", "Atlas", "Jolt")
METHODS = ("MC", "Baseline", "TD", "PPO")
GRIDS = {m: [(rate, None) for rate in (1e-4, 3e-4, 1e-3, 3e-3)] for m in METHODS[:-1]}
GRIDS["PPO"] = [(r, c) for r in (1e-4, 3e-4) for c in (.1, .2)]
SEEDS = dict(grid=[30011, 30027], study=[40011+16*i for i in range(8)],
             screen=[50021, 50039], compare=[60017+16*i for i in range(5)])
TIMING = dict(grid=(111000,8), study=(222000,16), screen=(333000,8),
              compare=(444000,10), show=(555000,5))
BUDGET = dict(grid=[256,512], study=[1024], screen=[256], compare=[512])
MILESTONES = (0, 1, 16, 32, 51, 64, 102, 128, 192, 256, 384, 512, 640, 768, 896, 1024)
# 3 by 2 permutations
MEDLEYS = [(i,j) for i in range(1,4) for j in range(1,4) if i!=j]


def starts(group):
    root, n = TIMING[group]
    rng = np.random.default_rng([2143704, root])
    out = []
    for i in range(n):
        # 48..68 vs 69..88, 144..164 vs 165..184. Rotate over four cells.
        a = rng.integers(69,89) if i%2 else rng.integers(48,69)
        b = rng.integers(165,185) if i%4>=2 else rng.integers(144,165)
        out.append((root+i, int(a), int(b)))
    return out


def courses(a,b,medleys=False):
    for i in range(4):
        yield str(i)*3, np.full(256, i)
    for x in (1,2,3):
        for u,v in ((0,x),(x,0)):
            w = np.full(256, u)
            w[a:b] = v
            yield f"{u}{v}{u}", w
    if medleys:
        for i,j in MEDLEYS:
            yield f"0{i}{j}0", np.repeat([0,i,j,0],64)


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def generate():
    files = ["protocol.py", "design/IMPOSSIBLE_OLYMPICS_PLAN.md",
             "design/ALGORITHM_COMPARISON_PLAN.md", "core/arena.py", "core/forks.py"]
    return json.dumps(dict(seeds=SEEDS, grids=GRIDS, budget=BUDGET, milestones=MILESTONES,
                           starts={g:starts(g) for g in TIMING}, camps=CAMPS,
                           checksums={f:digest(ROOT/f) for f in files}), indent=2)+"\n"


def check():
    if not __debug__:
        raise RuntimeError("Keep contract checks enabled. Do not use python -O.")
    assert LOCK.read_text() == generate(), "Changed study protocol"


if __name__ == "__main__":
    if not LOCK.exists():
        with LOCK.open("x") as fh:
            fh.write(generate())
    check()
    print("Plan SHA-256", digest(LOCK))
