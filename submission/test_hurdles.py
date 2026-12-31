"""Regression checks for the distinct challenge, practice and spacing panels."""

import io
import unittest
from contextlib import redirect_stdout

import hurdles
from evidence_io import EVIDENCE, read_rows


class HurdleTests(unittest.TestCase):
    def test_report_outcomes(self):
        with redirect_stdout(io.StringIO()) as text:
            hurdles.check()
        self.assertIn("96.6875", text.getvalue())
        self.assertIn("Fast Living led only at 13.50 m", text.getvalue())

    def test_challenge_fixed_rule_and_reassignment(self):
        rows = list(read_rows(EVIDENCE / "controls/spring_challenge.csv"))
        with self.assertRaisesRegex(ValueError, "fixed order"):
            hurdles.challenge([dict(rows[0], fixed_74111="0"), *rows[1:]])
        # Two successful orders on this start. Switching between them preserves
        # the observed outcome but changes the reassignment expectation.
        with self.assertRaisesRegex(ValueError, "challenge outcomes"):
            hurdles.challenge([dict(rows[0], learned_74111="0"), *rows[1:]])

    def test_spring_matching(self):
        rows = list(read_rows(EVIDENCE / "supplement/spring.csv"))
        for field, replacement, message in (
            ("start", "other", "start"),
            ("middle_m", "13.5", "layout"),
            ("74111-ordinary", "0", "student finishes"),
        ):
            modified = dict(rows[0], **{field: replacement})
            with (
                self.subTest(field=field),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(ValueError, message),
            ):
                hurdles.spring([modified, *rows[1:]])

    def test_missing_seed(self):
        rows = list(read_rows(EVIDENCE / "supplement/spring.csv"))
        del rows[0]["74112-adversarial"]
        with self.assertRaisesRegex(ValueError, "training seeds"):
            hurdles.spring(rows)

    def test_repeated_practice_episode(self):
        rows = list(read_rows(EVIDENCE / "supplement/spring_practice.csv"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            hurdles.practice([*rows, rows[0]])

    def test_spacing_grid(self):
        rows = list(read_rows(EVIDENCE / "spacing/matched.csv"))
        for bad, message in (
            (rows[:-1], "Incomplete"),
            ([*rows, rows[0]], "duplicate"),
            ([dict(rows[0], physics_fast="other"), *rows[1:]], "physics"),
            ([dict(rows[0], heights_cm="22/12/32"), *rows[1:]], "layout"),
            ([dict(rows[0], Fast="1"), *rows[1:]], "finishes"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                hurdles.spacing(bad)
