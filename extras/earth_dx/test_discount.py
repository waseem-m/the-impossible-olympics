from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from earth_dx import comparison, discount, experiment
from tier1.common import read


class DiscountTests(unittest.TestCase):
    def test_only_discount_differs_between_displacement_arms(self):
        for seed in comparison.SEEDS:
            b = experiment.origin(seed)
            c = discount.specification(seed)
            comparison.validate_recipe(b, c)
            self.assertEqual(c["setup"], experiment.train.settings("biped", seed))
            c["setup"]["gamma"] = 1.
            with self.assertRaises(AssertionError):
                comparison.validate_recipe(b, c)

    @patch("tier1.train.check_space")
    def test_resume_preserves_discounted_trajectory(self, _space):
        with TemporaryDirectory() as tmp:
            full, split = Path(tmp)/"full", Path(tmp)/"split"
            discount.advance(full, 86201, 0, 10, 5)
            discount.advance(split, 86201, 0, 5, 5)
            discount.advance(split, 86201, 5, 10, 5)
            a, b = [torch.load(discount.block(p, 10)/"resume.pt", weights_only=True)
                    for p in (full, split)]
            for key in ("optimizer", "policy", "torch_rng", "numpy_rng"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            for k in ("poses", "falls", "worlds", "used"):
                self.assertEqual(a["totals"][k], b["totals"][k])
            self.assertEqual(a["origin"]["setup"]["gamma"], .99)
            self.assertEqual(read(split/"origin.json"), a["origin"])
            with self.assertRaises(AssertionError):
                experiment.advance(split, 86201, 10, 15, 5)

    def test_aligned_physical_starts(self):
        races = [dict(start=str(i), key=i, event="earth", applied=[80, 0, 0, 0],
                      survive=0, commands=80) for i in range(24)]
        comparison.aligned(races, races)
        with self.assertRaises(AssertionError):
            comparison.aligned([dict(races[0], start="other")] + races[1:], races)

    def test_configuration_table_opens_progress_and_final_reports(self):
        for complete in (False, True):
            first = comparison.render({}, complete).split("\n\n", 1)[0]
            self.assertTrue(first.startswith("| Setting | A · Historical T1 | B ·"))
            self.assertIn("| C · Discounted displacement |", first)
            self.assertIn("| Discount γ | 0.99 | 1.0 | 0.99 |", first)
            self.assertIn("| Seeds shared by A, B and C | 3 | 3 | 3 |", first)
            self.assertIn("| Additional seeds shared by B and C | — | 2 | 2 |", first)

    def test_contrasts_use_their_own_complete_cohorts(self):
        def runs(x, up):
            return [dict(metres=x, survive=int(i < up)) for i in range(24)]

        data = {(150, s): dict(A=runs(2., 21), B=runs(6., 24), C=runs(4., 20))
                for s in comparison.PAIRS}
        text = comparison.render(data, False)
        self.assertIn("C − A | +2.00 m | 3/3 | +0.100", text)
        self.assertNotIn("| C − B |", text)
        for seed in (86204, 86205):
            data[150, seed] = dict(B=runs(7., 24), C=runs(8., 19))
        text = comparison.render(data, False)
        self.assertIn("C − B | -0.80 m | 2/5 | —", text)
        self.assertIn("C − A | +2.00 m | 3/3 | +0.100", text)
        del data[150, 86203]
        self.assertNotIn("| C − A |", comparison.render(data, False))
