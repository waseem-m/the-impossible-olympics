"""Post-training polling should mature old forecasts without moving the split."""
import unittest
from copy import deepcopy

from . import accuracy
from .test_accuracy import snapshot


END = 6 * 3600


def snapshots(until):
    return [dict(snapshot(t), total=10*END, decisions=10*min(t, END))
            for t in range(0, until+1, 180)]


class CompletedTraining(unittest.TestCase):
    def test_frozen_split_allows_earlier_horizons_to_mature(self):
        at_finish, later, final, extra = [
            accuracy.backtest(snapshots(END + delay), []) for delay in (0, 1800, 7200, 14400)
        ]
        self.assertEqual(final["training_complete_at"], END)
        for result in (at_finish, later, final, extra):
            self.assertEqual(result["split"], 2*END/3)
            self.assertEqual(result["chosen"], at_finish["chosen"])
            for m in ("30", "60", "120"):
                self.assertEqual(result["horizons"][m]["train"], at_finish["horizons"][m]["train"])
        for m, count in (("30", 31), ("60", 21), ("120", 1)):
            def size(result):
                return result["horizons"][m]["holdout"]["previous"]["n"]
            self.assertEqual(size(at_finish), count)
            self.assertEqual(size(later), min(count+10, 40))
            self.assertEqual(size(final), 40)
        self.assertEqual(final["horizons"], extra["horizons"])

    def test_stale_inputs_after_completion_are_not_training_origins(self):
        # The first issue crosses completion. The second issue has stale input
        # and is published at completion. Later snapshots and issues lack totals.
        before = dict(at=END-360, asof=END-360, issued_at=END-360,
                      decisions=10*(END-360), prediction=2, training_15m=4, model_version="v")
        late = dict(before, at=END-1, asof=END-180, issued_at=END, decisions=10*(END-180))
        after = dict(before, at=END+180, asof=END+180, issued_at=END+180, decisions=10*END)
        history = [before, late, after]
        rows = snapshots(END+3600)
        for r in rows:
            if r["at"] != END:
                del r["total"]
        original = deepcopy((history, rows))
        def short(now):
            return accuracy.concurrent(history, [], now, rows)["v"]["training"]["15"]
        self.assertEqual(short(END+539)["n"], 0)
        self.assertEqual(short(END+540)["n"], 1)
        self.assertEqual(short(END+540)["mae"], 0)
        self.assertEqual(short(END+540), short(END+3600))
        def long(now):
            return accuracy.backtest([r for r in rows if r["at"] <= now], history)["prospective"]
        self.assertEqual(long(END+1439)["n"], 0)
        self.assertEqual(long(END+1440)["n"], 1)
        self.assertEqual(long(END+1440)["mae"], 0)
        self.assertEqual(long(END+1440), long(END+3600))
        self.assertEqual((history, rows), original)

    def test_missing_budget_does_not_turn_a_plateau_into_completion(self):
        rows = snapshots(END+3600)
        for r in rows:
            del r["total"]
        self.assertIsNone(accuracy.backtest(rows, [])["training_complete_at"])
        # One matching registration elsewhere in the same series is sufficient.
        rows[-1]["total"] = 10*END
        self.assertEqual(accuracy.backtest(rows, [])["training_complete_at"], END)

    def test_frozen_end_uses_the_full_window_with_irregular_status_times(self):
        rows = snapshots(END+1800)
        # Last origin is 180s before completion. The nearest endpoint arrives
        # 60s early, but the measured budget has already been exhausted.
        rows[-2]["at"] -= 60
        previous = accuracy.backtest(rows, [])["metrics"]["previous"]
        self.assertEqual(previous["n"], 40)
        self.assertAlmostEqual(previous["mae"], sum(range(1, 10))/40)
