"""Counterexamples for matched policy comparisons in Tables 7–9."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import distillation as sd
from evidence_io import EVIDENCE, read_rows


class DistillationTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(read_rows(EVIDENCE / "supplement/living.csv"))

    def test_same_evidence_in_reverse_order(self):
        with redirect_stdout(StringIO()):
            sd.check_living(reversed(self.rows))

    def test_incomplete_or_duplicate_case(self):
        with self.assertRaisesRegex(ValueError, "distinct starts"):
            sd.matched_panels(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sd.matched_panels([*self.rows, self.rows[0]])

    def test_missing_student(self):
        del self.rows[0]["208571-sd"]
        with self.assertRaisesRegex(ValueError, "training seeds"):
            sd.matched_panels(self.rows)

    def test_case_identity_changes(self):
        for field in ("start", "physics", "layout", "parent"):
            with self.subTest(field=field):
                # Swap valid values so the marginal distributions remain intact.
                rows = self.rows.copy()
                second = next(i for i, r in enumerate(rows) if r[field] != rows[0][field])
                rows[0], rows[second] = rows[0].copy(), rows[second].copy()
                rows[0][field], rows[second][field] = rows[second][field], rows[0][field]
                with self.assertRaisesRegex(ValueError, "source panel"):
                    sd.matched_panels(rows)

    def test_guided_seeds_swapped_but_aggregate_unchanged(self):
        for row in self.rows:
            row["208571-sd"], row["208572-sd"] = row["208572-sd"], row["208571-sd"]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "Figure 5"):
            sd.check_living(self.rows)

    def test_conservation_checks(self):
        for bad in (
            sd.Outcomes(55, 118, 46, 101),
            sd.Outcomes(55, 119, 115, 170),
            sd.Outcomes(55, 119, 46, 100),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "retention"):
                sd.verify_totals(bad, 174, 288)

    def test_pilot_changed(self):
        rows = list(read_rows(EVIDENCE / "controls/wide_pilot.csv"))
        rows[0]["finishes"] = str(int(rows[0]["finishes"]) - 1)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "Table 7"):
            sd.wide_pilot(rows)
