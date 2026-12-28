from copy import deepcopy
from datetime import datetime
import unittest

from .view import html_page, markdown


class Views(unittest.TestCase):
    def setUp(self):
        self.at = t = datetime.fromisoformat("2026-12-28T22:05:00+00:00").timestamp()
        self.row = {
            "at": t, "asof": t - 600, "warnings": [],
            "grant": {"corrected": 13, "visual": 5, "generic": 3, "critic_requested": 1},
            "decisions": 2500, "total": 10000, "rate": 60, "prediction": 62.5,
            "costs": {"Motor": 15.5},
            "stages": [
                {"name": "Mandatory package", "eta": t + 3600, "low": t + 1800, "high": t + 5400,
                 "state": "running", "note": "One worker reserved"},
                {"name": "Endpoint", "eta": t + 7200, "low": t + 6600, "high": t + 9000,
                 "state": "queued", "note": "After drain"},
            ],
            "scenarios": {"No replay": t + 3000, "Replay": None},
            "deadlines": [{"label": "First cut", "at": t + 4500, "stage": "Mandatory package"},
                          {"label": "Freeze", "at": t + 5400, "stage": "Endpoint"}],
            "attribution": {"Cost": 300}, "legacy": t + 3500,
        }
        self.accuracy = {"metrics": {"steady": {"n": 9, "mape": 12.34, "mae": 6.78}}}

    def reports(self):
        return html_page(self.row, [], self.accuracy), markdown(self.row, self.accuracy)

    def test_local_dates_margins_and_impact(self):
        for report in self.reports():
            for field in ("29 Dec 2026 00:05", "28 Dec 2026 23:55", "29 Dec 2026 01:05",
                          "25.0%", "62.50", "15 min spare", "15 min late", "At risk",
                          "30 min late", "Miss", "10 min earlier", "5 min later",
                          "uncalibrated", "12.34%", "6.78", "15.50"):
                self.assertIn(field, report)

    def test_missing_data_and_blocked(self):
        self.row.update(rate=None, prediction=None, total=0, decisions=0, warnings=["Stale feed"])
        self.row["stages"][0].update(state="blocked", low=None, eta=None, high=None)
        self.accuracy = {"metrics": {"steady": {"n": 0, "mape": None, "mae": None}}}
        for report in self.reports():
            self.assertIn("Stale feed", report)
            self.assertIn("blocked", report)
            self.assertIn("Unavailable", report)
            self.assertNotIn("None", report)
            self.assertNotIn("10 min earlier", report)
            self.assertNotIn("15 min spare", report)

    def test_history_is_bounded_and_read_only(self):
        earlier = dict(self.row, rate=59.1, at=self.at - 60)
        first = dict(self.row, rate=41.34, at=self.at - 100)
        history = [first] + [earlier] * 95
        before = deepcopy((history, self.row))
        page = html_page(self.row, history, self.accuracy)
        self.assertIn("96 snapshots", page)
        self.assertIn("59.10", page)
        self.assertNotIn("41.34", page)
        self.assertIn('<th scope="col">Snapshot', page)
        self.assertEqual(page.count("<svg"), 2)
        self.assertEqual((history, self.row), before)

    def test_replay_and_issued_forecasts_are_distinct(self):
        self.accuracy.update(
            chosen="steady", prospective={"n": 0, "mae": None, "mape": None},
            milestones={"Mandatory package": {"first_complete": None},
                        "Prior stage": {"first_complete": self.at, "n": 4, "mae_minutes": 2.54,
                                        "legacy_mae_minutes": None, "covered": 3, "range_n": 4}})
        for report in self.reports():
            self.assertIn("Holdout · steady (selected)", report)
            self.assertIn("As issued", report)
            self.assertIn("Prior stage", report)
            self.assertIn("3 / 4", report)

    def test_labels_stay_inert(self):
        self.row["warnings"] = ['<script>alert("hi")</script>']
        self.row["stages"][0]["note"] = "a|b\n[click](link) <img src=x>"
        page, md = self.reports()
        for report in (page, md):
            self.assertNotIn("<script", report)
            self.assertNotIn("<img", report)
            self.assertIn("&lt;script&gt;", report)
        self.assertIn(r"a\|b \[click\](link)", md)
        self.assertNotIn("https:", page)
        self.assertNotIn("http:", page)
