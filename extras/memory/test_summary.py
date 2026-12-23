"""Small, asymmetric checks of the counterfactual tabulations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest
from unittest.mock import patch

from memory import crossing_report as cr


class PairedTables(unittest.TestCase):
    def test_denominators_and_orientation(self):
        blocks = {}
        for s in range(3):
            for k in range(5):
                trials = {}
                for m in cr.CONDITIONS:
                    success = m in ("projected", "12-12") or k == 0
                    trials[m] = dict(prefix=2 if success else 1, failure="collision",
                                     arrive=int(success), finish=0, legal_at_cue=int(k < s+2),
                                     cue_speed=3., cue_height=1.2, cue_tilt=-.4)
                blocks["academy", s, k] = trials
        with TemporaryDirectory() as tmp, patch.object(cr, "SEEDS", range(3)), \
                patch.object(cr, "PASSKEYS", range(5)), patch.object(cr, "COHORT", ("academy",)):
            cr.summarize(blocks, Path(tmp))
            with (Path(tmp) / "effects.csv").open() as f:
                rows = {(r["group"], r["effect"]): r for r in csv.DictReader(f)}
            self.assertEqual(float(rows["all", "arrival_projected_solid"]["estimate"]), .8)
            self.assertEqual(float(rows["all", "arrival_empty_projected"]["estimate"]), -.8)
            self.assertEqual(float(rows["all", "two_accurate_inverted"]["estimate"]), .4)
            selected = rows["first_secure", "arrival_projected_solid"]
            self.assertAlmostEqual(float(selected["pooled"]), 2/3)
            self.assertAlmostEqual(float(selected["estimate"]), (.5 + 2/3 + .75)/3)
