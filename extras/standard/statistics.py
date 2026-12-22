"""Paired estimates. Keep courses together, resample original roots and keys separately."""

import hashlib
import numpy as np

DRAWS = 10000
LEVELS = ("standard", "shifted", "novel", "mean")


def percentile(values):
    return tuple(np.quantile(values, [0.025, 0.975]))


def crossed(x, tag, draws=DRAWS):
    """Return arithmetic mean and a two-dimensional percentile interval.

    Input shape is independent units × keys. Collapse paired distributions and
    nested practice replicates before calling. A row of length one in the
    first dimension gives only reset uncertainty.
    """
    y = np.asarray(x, np.float64)
    m, n = y.shape
    assert m and n and np.isfinite(y).all()
    if np.max(y) == np.min(y):
        return (float(y.mean()),) * 3
    rng = np.random.default_rng(int(hashlib.sha256(("audit1:" + tag).encode()).hexdigest()[:16], 16))
    w = rng.multinomial(n, [1 / n] * n, size=draws) / n
    if m > 1:
        a = rng.multinomial(m, [1 / m] * m, size=draws) / m
        scores = ((a @ y) * w).sum(1)
    else:
        scores = w @ y[0]
    lo, hi = percentile(scores)
    return tuple(map(float, (y.mean(), lo, hi)))


def flips(diff):
    """Exact two-sided paired random-sign reference conditional on evaluation keys."""
    x = np.asarray(diff, float)
    assert x.ndim == 1 and len(x) <= 16 and np.isfinite(x).all()
    target = abs(x.sum())
    draws = np.array([0.0])
    for v in x[x != 0]:
        draws = np.concatenate([draws - v, draws + v])
    return float((np.abs(draws) >= target - 1e-10).mean())


def holm(p):
    keys = sorted(p, key=p.get)
    adjusted = {}
    bound = 0.0
    for i, k in enumerate(keys):
        bound = max(bound, (len(keys) - i) * p[k])
        adjusted[k] = min(1.0, bound)
    return adjusted


def duel(t, u):
    """Ticks to a legal finish, zero for any failure; positive means left wins."""
    a = np.asarray(t)
    b = np.asarray(u)
    aa = np.where(a == 0, np.inf, a)
    bb = np.where(b == 0, np.inf, b)
    return (aa < bb).astype(int) - (bb < aa).astype(int)


def effects(diff, tag, units):
    x = np.asarray(diff, float)
    assert x.ndim == 2 and len(x) == units
    a, b, d = crossed(x, tag)
    u = x.mean(1)
    return dict(
        effect=round(a, 6),
        low=round(b, 6),
        high=round(d, 6),
        unit_min=round(float(u.min()), 6),
        unit_max=round(float(u.max()), 6),
        positive=int((u > 1.0e-10).sum()),
        negative=int((u < -1.0e-10).sum()),
        tied=int((abs(u) <= 1.0e-10).sum()),
    )
