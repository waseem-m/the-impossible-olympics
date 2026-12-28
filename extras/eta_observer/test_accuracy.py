"""Small deterministic histories only; no filesystem or live campaign access."""

import json
import unittest
from datetime import datetime

from eta_observer.accuracy import backtest, predict


def snapshot(t, start=0):
    return {
        "at": start + t, "decisions": 10 * t, "grant": {"corrected": 2},
        "training_rates": [4, 6], "worker_seconds": {"prior": t, "measure": t},
        "expected": {"all": start + 100000 + t / 2},
    }


class ThroughputTests(unittest.TestCase):
    def test_empty_and_sparse(self):
        result = backtest([], [])
        self.assertIsNone(predict([], result["chosen"]))
        self.assertIsNone(result["metrics"]["previous"]["mape"])
        self.assertEqual(result["prospective"]["n"], 0)
        self.assertIsNone(predict([snapshot(0), snapshot(2500)], "previous"))
        self.assertEqual(predict([snapshot(0)], "legacy"), 12)
        json.dumps(result, allow_nan=False)

    def test_rate_uses_wall_time_and_training_mix(self):
        rows = [snapshot(0), snapshot(1750), snapshot(3600)]
        rows[1]["worker_seconds"] = {"prior": 2700, "measure": 800}
        rows[1]["decisions"] = 27000
        self.assertAlmostEqual(predict(rows, "previous"), 9000 / 1850)
        self.assertEqual(predict(rows, "smoothed"), 10)
        # Training consumed 900 of 3700 recent worker-seconds. The new grant
        # permits only one worker, at ten decisions per training second.
        rows[-1]["grant"]["corrected"] = 1
        self.assertAlmostEqual(predict(rows, "workload"), 10 * 900 / 3700)
        del rows[-1]["worker_seconds"]
        self.assertIsNone(predict(rows, "workload"))

    def test_holdout_never_selects_predictor(self):
        rows = [snapshot(i * 180) for i in range(241)]
        baseline = backtest(rows, [])
        self.assertEqual(baseline["chosen"], "previous")
        for r in rows:
            if r["at"] > baseline["split"]:
                r["decisions"] += 2 * (r["at"] - baseline["split"])
        result = backtest(rows, [])
        self.assertEqual(result["chosen"], "previous")
        for horizon in ("30", "60", "120"):
            data = result["horizons"][horizon]
            self.assertEqual(data["train"], baseline["horizons"][horizon]["train"])
            self.assertEqual(data["holdout"]["legacy"]["mae"], 0)
            self.assertGreater(data["holdout"]["previous"]["mae"], 0)
        self.assertEqual(result["metrics"]["previous"]["n"], 71)
        self.assertEqual(result["prospective"]["n"], 0)

    def test_stalls_count_only_toward_absolute_error(self):
        rows = [dict(snapshot(i * 180), decisions=0) for i in range(121)]
        metrics = backtest(rows, [])["metrics"]["legacy"]
        self.assertGreater(metrics["n"], 0)
        self.assertEqual(metrics["mae"], 12)
        self.assertEqual(metrics["n_pct"], 0)
        self.assertIsNone(metrics["mape"])

    def test_fixed_audit_uses_original_stride_and_starting_speed(self):
        start = datetime.fromisoformat("2026-12-28T11:26:00+02:00").timestamp()
        rows = [snapshot(i * 182.5, start) for i in range(123)]
        rows[-1]["training_rates"][1] = 100
        audit = backtest(rows, [])["audit"]
        self.assertEqual(audit["legacy"]["optimistic"], 12)
        self.assertAlmostEqual(audit["legacy"]["median_ape"], 20)
        self.assertEqual(audit["previous"]["n"], 11)
        self.assertEqual(audit["previous"]["mape"], 0)
        drift = audit["drift"]
        minutes = (drift["end"] - drift["start"]) / 60
        self.assertAlmostEqual(drift["progress_minutes"], minutes / 6)
        self.assertAlmostEqual(drift["repricing_minutes"], minutes / 3)
        self.assertNotIn("legacy", backtest(rows[4:], [])["audit"])


class ProspectiveTests(unittest.TestCase):
    def test_only_mature_issued_forecasts(self):
        issued = {"at": 30, "asof": 0, "decisions": 0, "prediction": 13}
        self.assertEqual(backtest([snapshot(1700)], [issued])["prospective"]["n"], 0)
        rows = [snapshot(1850)]
        history = [issued, dict(issued, at=500), dict(issued, at=1810, asof=1800, decisions=18000)]
        metrics = backtest(rows, history)["prospective"]
        self.assertEqual(metrics["n"], 1)
        self.assertEqual(metrics["mae"], 3)
        self.assertEqual(metrics["mape"], 30)

    def test_first_completion_scores_only_prior_predictions(self):
        stage = {"name": "Mandatory package", "state": "running", "eta": 900,
                 "low": 720, "high": 1000}
        issued = {"at": 20, "asof": 0, "decisions": 0, "legacy": 1200, "stages": [stage]}
        self.assertEqual(backtest([], [issued])["milestones"][stage["name"]]["n"], 0)
        done = dict(issued, at=980, asof=960, stages=[dict(stage, state="complete")])
        history = [
            issued, dict(issued, at=200, asof=180, stages=[dict(stage, high=950)]),
            done, dict(done, at=1200, asof=1180),
        ]
        result = backtest([], history)["milestones"][stage["name"]]
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["first_complete"], 960)
        self.assertEqual(result["mae_minutes"], 1)
        self.assertEqual(result["bias_minutes"], -1)
        self.assertEqual(result["coverage_pct"], 50)
        self.assertEqual(result["legacy_mae_minutes"], 4)

    def test_verified_completion_timestamp_precedes_poll(self):
        row = {"at": 250, "asof": 240, "decisions": 20,
               "stages": [{"name":"x","state":"complete","eta":200,"actual":200}]}
        self.assertEqual(backtest([], [row])["milestones"]["x"]["first_complete"],200)
