"""Paired rankings with training histories and reset keys crossed, events nested."""
import math
from functools import lru_cache
import numpy as np

DRAWS = 12000
SEED = 1234523


@lru_cache(maxsize=6)
def samples(nr, nk, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    weights = []
    for size in (nr, nk):
        if size <= 0:
            raise ValueError("Empty block")
        idx = rng.integers(size, size=(draws, size))
        table = np.zeros((draws, size), dtype=float)
        np.add.at(table, (np.arange(draws)[:, None], idx), 1./size)
        table.setflags(write=False)
        weights.append(table)
    return weights


def sign_test(v):
    keep = v[np.abs(v) > 1.e-12]
    k, n = int((keep > 0).sum()), len(keep)
    return min(1., sum(math.comb(n, i) for i in range(min(k, n-k)+1))*2/2**n)


def interval(v, alpha):
    return np.quantile(v, (alpha/2, 1-alpha/2)).tolist()


def estimate(x):
    """x[training block, reset key]. Subtract paired arms and reduce events first."""
    x = np.asarray(x, float)
    assert x.ndim == 2 and np.isfinite(x).all()
    s, k = samples(*x.shape)
    boot = np.sum((k@x.T)*s, axis=1)
    v = x.mean(1)
    return dict(blocks=len(v), keys=x.shape[1], effect=float(v.mean()),
                seeds=v.tolist(), interval95=interval(boot, .05), sign=sign_test(v))


def holm(entries):
    """All registered slots must be present, including any ineligible p=1."""
    assert len(entries) == 8
    current, result = 0., {}
    for i, key in enumerate(sorted(entries, key=entries.get)):
        current = min(1., max(current, (len(entries)-i)*entries[key]))
        result[key] = current
    return result


def take(x, choices):
    return np.take_along_axis(x, choices[..., None], axis=-1)[..., 0]


def reassign(outcomes, choices, weights):
    """Mean over all permutations WITHIN body, seed and assigned law, including self.

    Each bootstrapped key is a separate slot even when sampled repeatedly.
    The expectation is the dot product of the resampled timing distribution
    with the response to each time over the same resampled cohort.
    """
    s, n, laws, actions = outcomes.shape
    assert choices.shape == (s, n, laws) and weights.shape[1] == n
    def reduce(values):
        flat = values.transpose(1, 0, 2, 3).reshape(n, -1)
        return (weights@flat).reshape(len(weights), s, laws, actions)
    frequencies = np.eye(actions)[choices]
    return (reduce(outcomes)*reduce(frequencies)).sum(axis=-1).mean(axis=-1)


def adaptation(outcomes, choices, fixed):
    """Return paired benefits, positive means the opponent reduced the athlete score."""
    outcomes = np.asarray(outcomes, float)
    assert np.isfinite(outcomes).all()
    nr, nk, nl, na = outcomes.shape
    selected = take(outcomes, choices).mean(-1)
    fixed_score = take(outcomes, np.broadcast_to(fixed[:, None], (nr, nk, nl))).mean(-1)
    mean = np.full((1, nk), 1./nk)
    shuffled = reassign(outcomes, choices, mean)[0]
    s, k = samples(nr, nk)
    shuffled_draws = np.concatenate([reassign(outcomes, choices, chunk)
                                     for chunk in np.array_split(k, 24)])
    result = dict(learned=selected.mean(1).tolist(), fixed=fixed_score.mean(1).tolist(),
                  reassigned=shuffled.tolist(), random=outcomes.mean((1, 2, 3)).tolist())
    for method, arr, reps in (("fixed", fixed_score.mean(1), k@fixed_score.T),
                              ("reassigned", shuffled, shuffled_draws)):
        v = arr-selected.mean(1)
        boot = np.sum(s*(reps-k@selected.T), axis=1)
        result["benefit_"+method] = dict(effect=float(v.mean()), seeds=v.tolist(),
                                         interval975=interval(boot, .025),
                                         family=interval(boot, .00625))
    result["passes"] = bool(nr == 3 and all(result["benefit_"+m]["family"][0] > 0
                                             for m in ("fixed", "reassigned")))
    return result
