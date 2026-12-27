"""Identity of the scientific implementation. Paths outside v2 never supply receipts."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json, os

VERSION = "scientific-correction-v2"
EXTRAS = Path(__file__).resolve().parents[1]
LOCAL = EXTRAS.parents[1]/"rl-correction-local"
OUT = LOCAL / VERSION
TRAIN_END = 1798691400
CLOSE = 1798698600

def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()

def checksum(p):
    with open(p,'rb') as f:
        import hashlib
        return hashlib.file_digest(f,'sha256').hexdigest()

# Pin the transitive training and judging implementation, separately from the UI.
@lru_cache(None)
def sources():
    files = ('running.py measure.py academy/environment.py academy/exam.py clinic/visitors.py '
             'clinic/sight.py tier1/obstacles.py tier1/lane.py tier1/refinement.py tier1/rivals.py '
             'sprint80/race.py hpo/fit.py hpo/design.py fixed_race/sim.py fixed_race/courses.py '
             'fixed_race/lengths.py fixed_race/interventions.py fixed_race/coach.py '
             'overnight/hurdle_access.py overnight/stress.py overnight/academy_access.py overnight/self_starts.py correction/continuity.py overnight/control.py '
             'refinement/residual.py athlete_audit/benchmark.py athlete_audit/handoff.py '
             'athlete_audit/cat_falls.py finish_line/practice.py finish_line/data.py correction/kl.py correction/provenance.py').split()
    return {f:checksum(EXTRAS/f) for f in files}

@lru_cache(None)
def semantics():
    import mujoco, torch, stable_baselines3, numpy
    return digest([VERSION,sources(),mujoco.__version__,torch.__version__,
                   stable_baselines3.__version__,numpy.__version__])

def check(actual, expected, what):
    if actual != expected:
        raise ValueError(f"Rejected {what}: {actual!r} != {expected!r}")

def packet_ok(data):
    check(data.get('semantics'),semantics(),'sensor, simulator or training revision')

def validate_obs(expected, actual):
    import numpy as np
    if not np.array_equal(expected,actual) or not np.isfinite(actual).all():
        raise ValueError('Saved observation disagrees with reconstructed physical state')
