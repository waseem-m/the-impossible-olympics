"""Reject unpaired, incomplete, or numerically changed Act V results."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import final_evidence as final
from evidence_io import read_rows


class FinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(read_rows(final.ENDPOINTS / "final.csv"))

    def test_missing_duplicate_and_wrong_block(self):
        for bad, message in (
            (self.rows[1:], "Incomplete"),
            (self.rows + self.rows[:1], "Duplicate"),
            ([dict(self.rows[0], block="1")], "Invalid scenario"),
            ([dict(self.rows[0], Mix2C_s="nan")], "Invalid Mix2C"),
        ):
            with self.subTest(error=message), self.assertRaisesRegex(ValueError, message):
                final.matched_cases(bad)

    def test_same_totals_different_pairing(self):
        panel = final.matched_cases(self.rows)[48, "ordinary"]
        # Swap one gain and one loss. Individual finish totals and mean speeds
        # stay fixed, while the joint sample and paired contrast change.
        gain = next(i for i, r in enumerate(panel) if r["Mix2C_s"] and not r["Mix2_s"])
        loss = next(i for i, r in enumerate(panel) if not r["Mix2C_s"] and r["Mix2_s"])
        panel[gain] = dict(panel[gain], Mix2_s=panel[loss]["Mix2_s"], Mix2_failure="")
        panel[loss] = dict(panel[loss], Mix2_s="", Mix2_failure="fall")
        with self.assertRaisesRegex(ValueError, "Paired outcomes"):
            final.contrast(panel, 48, "ordinary", "Mix2")

    def test_earlier_selector_cannot_supply_unqualified_winner(self):
        def corrupted(path):
            for row in read_rows(path):
                if path.name == "Final-selection.csv" and row["passed"] == "False":
                    row["qualified"] = row["registered"]
                yield row

        with (
            patch.object(final, "read_rows", corrupted),
            self.assertRaisesRegex(ValueError, "Selection mismatch"),
        ):
            final.validation()

    def test_bootstrap_uses_all_paired_changes_in_key_order(self):
        calls = []
        reversed_cases = final.matched_cases(reversed(self.rows))
        self.assertEqual(reversed_cases, final.matched_cases(self.rows))

        def probe(changes, alpha):
            calls.append((len(changes), changes.count(1), changes.count(-1), alpha))
            if len(calls) == 1:
                return [0.1597222222222222, 0.2951388888888889]
            return [-0.1597222222222222, 0.0973090277777781]

        with redirect_stdout(io.StringIO()):
            final.bootstrap(probe)
        self.assertEqual(calls, [(288, 77, 12, 0.025), (144, 33, 37, 0.025)])
        with self.assertRaisesRegex(ValueError, "Table 11 interval"):
            final.bootstrap(lambda changes, alpha: [-1, 1])
