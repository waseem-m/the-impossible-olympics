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
             'athlete_audit/cat_falls.py finish_line/practice.py finish_line/data.py correction/kl.py correction/provenance.py correction/journal.py fixed_race/distill_transfer.py').split()
    return {f:checksum(EXTRAS/f) for f in files}

@lru_cache(None)
def semantics():
    import mujoco, torch, stable_baselines3, numpy
    # Maintain the scientific protocol ID only for explicitly reviewed recovery-only changes.
    return digest([VERSION,compatibility()['r41'],mujoco.__version__,torch.__version__,
                   stable_baselines3.__version__,numpy.__version__])

def check(actual, expected, what):
    if actual != expected:
        raise ValueError(f"Rejected {what}: {actual!r} != {expected!r}")

def packet_ok(data):
    if data.get('semantics')==semantics():
        if 'writer' in data and data['writer'] not in (writer(),digest(compatibility()['r41'])):
            raise ValueError('unregistered checkpoint writer')
        return
    check(data.get('semantics'),compatibility()['legacy'],'unregistered recovery state')
    if 'writer' in data:raise ValueError('incorrect predecessor format')

def validate_obs(expected, actual):
    import numpy as np
    if not np.array_equal(expected,actual) or not np.isfinite(actual).all():
        raise ValueError('Saved observation disagrees with reconstructed physical state')

@lru_cache(None)
def compatibility():
    """One read-only predecessor. The bridge is part of the tested source tree."""
    import mujoco, torch, stable_baselines3, numpy
    link=json.loads((EXTRAS/'correction/compatibility.json').read_text())
    check(sources(),link['consumer'],'registered writer build')
    check(digest(link['r41']), 'aadc2c2087c000ae9018ca2e934d6671dd81c49d2709af1c234cd0f2f5295d67', 'verified 4.1 producer')
    changed={k for k in set(link['r41'])|set(sources()) if link['r41'].get(k)!=sources().get(k)}
    check(changed,{'hpo/fit.py','correction/journal.py','correction/provenance.py'},'recovery-only revision')
    check(digest([VERSION,link['producer'],mujoco.__version__,torch.__version__,
                  stable_baselines3.__version__,numpy.__version__]),link['legacy'],'runtime parity')
    return link

def writer():
    return digest(compatibility()['consumer'])

def registration(record):
    if record['semantics']==semantics():
        check(record['sources'],sources(),'native registration')
        return
    cert=compatibility()
    check(record['revision'],cert['revision'],'predecessor code')
    check(record['sources'],cert['producer'],'predecessor sources')
    check(record['semantics'],cert['legacy'],'predecessor semantics')
    check(digest(record),cert['registration'],'frozen registration')
