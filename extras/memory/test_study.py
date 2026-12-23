import unittest

from memory.screen import select
from memory.train import PILOT, PILOT_SEEDS, curriculum
from memory.study import ARMS, EXAM, TOUR, RESTART, PROBE, SEEDS, menu, boundary


def cells(totals):
    return [dict(seed=s, arm=a, unit=20, skill=t, passes=totals[a][j][i])
            for a in PILOT for j, s in enumerate(PILOT_SEEDS)
            for i, t in enumerate(["stand", "recover", "run"])]


class Study(unittest.TestCase):
    def test_pilot_rule(self):
        low = {a: [(24, 12, 0), (24, 10, 5)] for a in PILOT}
        self.assertIsNone(select(cells(low))["choice"])
        data = {a: [(24, 12, 7), (24, 10, 5)] for a in PILOT}
        self.assertEqual(select(cells(data))["choice"], "light")
        data["heavy"] = [(24, 23, 22), (24, 24, 0)]
        self.assertNotIn("heavy", select(cells(data))["eligible"])
        data["medium"] = [(18, 23, 10), (16, 23, 16)]
        self.assertEqual(select(cells(data))["choice"], "medium")
        data["plain"] = [(24, 18, 18), (24, 16, 18)]
        self.assertIsNone(select(cells(data))["choice"])

    def test_study_is_separate_and_paired(self):
        self.assertEqual(set(PROBE), set(EXAM[:24]))
        self.assertEqual(len(set(EXAM) | set(TOUR) | set(RESTART)), 192)
        self.assertFalse(set(SEEDS) & set(PILOT_SEEDS))
        for seed in SEEDS:
            for a in ARMS:
                plan = menu(a, seed)
                self.assertEqual(plan[384, "race"], EXAM)
                self.assertEqual(plan[384, "tour"], TOUR)
                order, marks = curriculum(a, seed)
                self.assertEqual(order.count("race"), 192)
                for t, u in boundary(a).items():
                    self.assertEqual(order[3 * u-1], t)
                    self.assertNotEqual(order[3 * u], t)
                    self.assertIn(3 * u, marks)
                    self.assertIn((3 * u, t), plan)
                for t in ("stand", "recover", "run", "up", "stride", "low"):
                    self.assertEqual(plan[384, t], PROBE)
