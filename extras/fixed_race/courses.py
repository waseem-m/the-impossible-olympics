"""Deterministic course templates with separate pose and course random streams."""
from dataclasses import dataclass
import numpy as np

DISTANCES = {"biped": (40, 45, 50), "cat": (90, 100, 110)}
RUN_CAPS = (20, 25, 30, 40)
HURDLE_CAPS = {"biped": (12, 15, 18, 24), "cat": (30, 35, 40, 50)}
NATIVE_CAP = {("running","cat"):20, ("running","biped"):20,
              ("hurdles","cat"):30, ("hurdles","biped"):12}
HURDLE_LINE = {"cat": 80, "biped": 24}
RUN_RANGE = ((.40, .80), (.12, .50), (.55, .85))
HARD_MIN = (.25, .05, .35)
EXTREME = (.18, .03, .20)
# New wide reset namespaces. Training or checkpoint selection never sees independent keys.
SEEDS = {"calibrate": 1620300000, "recalibrate": 1620400000,
         "dev": 1620500000, "validation": 1620600000, "independent": 1620700000,
         "sensitivity": 1620800000, "later": 1620900000, "demo": 1621000000}


@dataclass(frozen=True)
class Section:
    start: float
    end: float
    law: int
    strength: float


def template(key, tier, easy=False, factor=None, level=None):
    if tier == "nominal":
        return ()
    rng = np.random.default_rng([731092, key])
    if factor is not None:
        return (Section(.35, .55, factor, float(level)),)
    count = int(rng.integers(1, 3)) if tier == "ordinary" else int(rng.integers(2, 4))
    length = rng.uniform(.10, .20, count)
    gap = .05 if tier == "ordinary" else 0.
    pad = np.full(count + 1, gap)
    pad[0] = pad[-1] = .10
    pad += (1. - sum(pad) - sum(length)) * rng.dirichlet(np.ones(count + 1))
    laws = rng.choice((1, 2, 3), size=count, replace=False)
    start = pad[0]
    out = []
    for i, (span, law) in enumerate(zip(length, laws)):
        lo, hi = RUN_RANGE[law-1]
        if tier == "hard":
            lo, hi = HARD_MIN[law-1], lo
        if easy:
            lo = (lo + hi) / 2
        out.append(Section(float(start), float(start+span), int(law), float(rng.uniform(lo,hi))))
        start += span + pad[i+1]
    return tuple(out)


def sections(course, distance):
    scaled = tuple(Section(s.start*distance,s.end*distance,s.law,s.strength) for s in course)
    for i,s in enumerate(scaled):
        assert 0 < s.start < s.end < distance and s.end-s.start >= .0999*distance
        assert i == 0 or s.start >= scaled[i-1].end
    return scaled


def current(course, position):
    return next((i for i,s in enumerate(course) if s.start <= position < s.end), -1)


def hurdles(key, body, tier, easy=False, factor=None, level=None):
    rng = np.random.default_rng([991816, key])
    cat = body == "cat"
    base = np.array([10,14,20,26,32,38,42] if cat else [12,22,32])
    hard = tier == "hard"
    if tier != "nominal":
        spread = 3 if cat else 2
        base = np.clip(base+rng.integers(0 if hard else -spread, spread+1, len(base)),
                       10 if cat else 12, 42 if cat else 34)
        if easy:
            base = np.minimum(base, 37 if cat else 30)
    if factor == "height":
        base = np.minimum(base + int(level), 46 if cat else 38)
    height = rng.permutation(base)
    first, last, nominal = (10.,70.,10.) if cat else (6.,20.,7.)
    margin = (1.5 if hard else 1.) if cat else (1.25 if hard else .5)
    if easy:
        margin /= 2
    if factor == "gap":
        margin = abs(float(level))
    if factor == "gap":
        deviation = np.linspace(-float(level), float(level), len(base)-1)
    else:
        direction = rng.uniform(-1.,1.,len(base)-1)
        direction -= direction.mean()
        deviation = direction / max(.01, np.max(abs(direction))) * margin * rng.uniform(.2,1.)
    gaps = np.full(len(base)-1, nominal) + (deviation if tier != "nominal" else 0)
    positions = np.r_[first,first+np.cumsum(gaps)]
    assert abs(positions[-1]-last)<1e-9 and min(gaps)>=5.75-1e-9
    return tuple((float(x),int(h)) for x,h in zip(positions,height))
