import unittest

import numpy as np

from academy.environment import EXAMS
from academy.tables import TYPE, STATUS, SKILLS
from academy.train import SLOT
from memory import study, restart
from memory.baselines import ADDED, AGES
from memory.extension import FIELD, SEEDS, EXAM, PROBE, TOUR, order, homework, RESTART
from memory.races import UNIT, area, milestones, contrasts, compute


class AddedTests(unittest.TestCase):
    def test_plans_no_duplicate_tests(self):
        for s in SEEDS:
            for a in FIELD:
                extra = homework(a, s)
                planned = {} if a in ADDED else study.menu(a, s)
                self.assertTrue(set(extra).isdisjoint(planned))
                exams = {**planned, **extra}
                for u in AGES:
                    self.assertEqual(exams[u*3, "race"][:24], PROBE)
                self.assertEqual(exams[384,"race"], EXAM)
                self.assertEqual(exams[384,"tour"], TOUR)
                for t in EXAMS[:-1]:
                    self.assertEqual(exams[384,t], PROBE)
                self.assertEqual(len(order(a,s))*SLOT, 12_582_912)
                self.assertEqual(order(a,s).count("race"), 384 if a=="direct" else 192)
            self.assertEqual(order("progressive",s), ["low"]*96 + ["medium"]*96 + ["race"]*192)
            self.assertEqual(homework("direct",s)[192,"race"], EXAM)
        self.assertEqual(len(AGES), 24)

    def test_first_observed_censor_and_irregular_areas(self):
        y = np.asarray(AGES)/128.
        self.assertAlmostEqual(area(y), .5)
        self.assertEqual(milestones(y), dict(first=3*UNIT, sustained=36*UNIT))
        y = np.zeros(len(AGES))
        self.assertEqual(milestones(y), dict(first=None, sustained=None))
        y[-1] = 1.
        self.assertEqual(milestones(y), dict(first=128*UNIT, sustained=None))
        self.assertAlmostEqual(area(y), 4/128.)

    def test_direction_ties_and_family(self):
        y = np.zeros((len(SEEDS),len(EXAM)), dtype="u1")
        z = np.ones_like(y)
        result = contrasts(dict(coach=y, direct=z, progressive=y))
        self.assertEqual([x["direction"] for x in result], ["lower", "inconclusive"])
        self.assertAlmostEqual(result[0]["estimate"], -1.)
        self.assertAlmostEqual(result[0]["holm"], 4/2**16)

    def test_pipeline_with_every_dq_except_one_fast_lane(self):
        def group(keys, t, win=False):
            block = np.zeros(len(keys), dtype=TYPE)
            block["key"] = keys
            block["skill"] = SKILLS.index(t)
            block["stop"] = 3456
            block["fall"] = -1 if win else 3456
            block["hit"] = -1
            block["status"] = STATUS.index("pass" if win else "fall")
            block["success"] = int(win)
            if win:
                block["prefix"] = block["jumps"] = 3
            return block
        x, transfers = {}, {}
        for s in SEEDS:
            for a in FIELD:
                for u in AGES:
                    x[s,a,u,"race"] = group(EXAM if u==128 or (u==64 and a=="direct") else PROBE,
                                             "race", a=="coach" and u==128)
                for t in (*EXAMS[:-1],"tour"):
                    x[s,a,128,t] = group(TOUR if t=="tour" else PROBE, t)
            for a in (*FIELD, "fresh"):
                for m in restart.STAGES:
                    transfers[s,a,m,"race"] = group(RESTART, "race")
        summary = compute(x, transfers)
        self.assertEqual(len(summary["curves"]), 7*16*len(AGES))
        self.assertEqual(len(summary["transfer"]), 8*16)
        self.assertEqual(len(summary["paired"]), 6*16)
        self.assertTrue(all(r["win"]==96 and r["both_out"]==0 for r in summary["paired"]))
        self.assertTrue(all(r["direction"]=="higher" for r in summary["contrasts"]))
        stats = {r["arm"]:r for r in summary["final"]}
        self.assertAlmostEqual(stats["coach"]["success_area"], 4/128.)
        self.assertAlmostEqual(stats["coach"]["legal_speed"], 24/6.912)
        self.assertIsNone(stats["direct"]["legal_speed"])
