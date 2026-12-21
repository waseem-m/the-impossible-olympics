"""Constructed boundary tests for the jury puzzle. No poses or results generated."""

from itertools import product
import unittest

from academy.cases import case, verdict, focus, select


def racer(stop=3000, hit=-1, fall=-1, metres=24.0):
    return dict(
        stop=stop,
        hit=hit,
        success=int(hit < 0 and fall < 0 and metres >= 24),
        fall=fall,
        metres=metres,
        bars=[dict(hit=hit if j == 1 else -1, cross=1500 + j * 500) for j in range(3)],
    )


class Jury(unittest.TestCase):
    def test_order_and_foul(self):
        x, y = racer(3021), racer(3020, hit=1240)
        self.assertEqual(case(x, y), "early_hit")
        self.assertEqual(case(y, x), "early_hit")
        self.assertIsNone(case(racer(3020), y))
        self.assertIsNone(case(racer(3019), y))
        self.assertIsNone(case(racer(6000), y))
        self.assertIsNone(case(x, racer(3000, 1240, 3000)))
        self.assertIsNone(case(x, racer(3000, 1240, metres=23.99)))
        self.assertEqual(case(x, racer(2999)), "clean_pair")
        self.assertEqual(case(y, racer(3010, 300)), "two_hits")
        self.assertEqual(verdict([x, y]), "0")
        self.assertEqual(verdict([y, x]), "1")
        self.assertEqual(verdict([x, x]), "shared")
        self.assertEqual(verdict([y, y]), "neither")
        self.assertEqual(focus([x, y]), (1240, 1, 1))
        self.assertEqual(focus([x, x]), (2500, 0, 2))
        self.assertEqual(focus([x, racer(2998)]), (2500, 1, 2))
        self.assertEqual(focus([y, y]), (1240, 0, 1))

    def test_unique_types_and_counts(self):
        actors = [racer(4000), racer(3200), racer(3050, 200), racer(3400, 20), racer(4100, 300)]
        ids = (3, 1, 2)
        keys = (8, 5)
        out = select({(s, k, j): actors[j] for s, k, j in product(ids, keys, range(5))}, ids, keys)
        self.assertEqual(out["pairs"], 60)
        self.assertEqual(out["counts"], {"early_hit": 18, "clean_pair": 6, "two_hits": 18})
        self.assertEqual(len(out["cards"]), 3)
        self.assertTrue(all((c["seed"], c["key"]) == (1, 5) for c in out["cards"]))
        self.assertEqual(
            {c["question"]: sorted(c["order"]) for c in out["cards"]},
            {"early_hit": [0, 2], "clean_pair": [0, 1], "two_hits": [2, 3]},
        )
        for c in out["cards"]:
            self.assertEqual(c["order"][0] > c["order"][1], int(c["code"][-1], 16) % 2 == 1)
