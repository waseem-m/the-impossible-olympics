"""Use the small, read-only GitHub fixtures in test cases only.

The complete local project reads its full archived runs. A source checkout
does not need to pre-populate results/ or put test weights on a training path.
"""
from contextlib import ExitStack
from unittest.mock import patch
from functools import wraps
from practice import ROOT, OUT

SAMPLES = ROOT / "tests" / "fixtures"
DATA = SAMPLES if SAMPLES.is_dir() else OUT


def recorded(fn):
    """Resolve early development samples inside this one test, then restore."""
    @wraps(fn)
    def run(*args, **kwargs):
        if DATA == OUT:
            return fn(*args, **kwargs)
        import measure
        import ledger
        import compare
        with ExitStack() as scope:
            for module in (measure, ledger, compare):
                scope.enter_context(patch.object(module, "OUT", DATA))
            return fn(*args, **kwargs)
    return run
