import unittest

import numpy as np
from academy.environment import Lesson, track
from academy.projection import Students
from memory.crossing import CONDITIONS, GHOST, configure, decision, paired, published, simulate


class Diagnostic(unittest.TestCase):
    def test_contact_filter_is_private(self):
        for m in CONDITIONS:
            e = Lesson(record=True)
            _, height = configure(e, 330000, m)
            i = e.model.geom("gate1").id
            solid = int(m not in GHOST)
            self.assertEqual((e.model.geom_contype[i], e.model.geom_conaffinity[i]), (solid, solid))
            original = track(e.bars)
            self.assertEqual(original.geom_contype[i], 1)
            self.assertEqual(original.geom_conaffinity[i], 1)
            for j in (0, 2):
                self.assertEqual(e.model.geom_contype[e.model.geom(f"gate{j}").id], 1)
            e.data.qpos[0] = 10.
            e.next = 1
            obs, cue = decision(e, m, height)
            self.assertTrue(cue)
            if m == "empty":
                self.assertFalse(obs[22:].any())
            else:
                self.assertAlmostEqual(obs[24], height * 3.)
                self.assertEqual(obs[22], 1.)
            np.testing.assert_array_equal(obs[:22], e.obs()[:22])

    def test_natural_match_and_hologram(self):
        with Students(seed=3301) as s:
            path, _ = s.source("academy", 128)
            expected = published()["academy", 3301, 330000]
            rows = paired((path, "academy", 3301, 330000, expected))
            self.assertEqual(len(rows), 7)
            self.assertGreater(rows[0]["cue"], 0)
            self.assertEqual(rows[0]["legal_at_cue"], 1)
            self.assertGreater(rows[0]["second_hit"], rows[0]["cue"])
            self.assertEqual(rows[1]["second_hit"], -1)
            self.assertNotEqual(rows[1]["trace"], rows[0]["trace"])

    def test_no_preemptive_change(self):
        with Students(seed=3301) as s:
            path, _ = s.source("academy", 128)
            solid, x, _, _ = simulate(path, 330000, "solid")
            ghost, y, _, _ = simulate(path, 330000, "projected")
            self.assertEqual(solid["cue"], ghost["cue"])
            # The first divergent command after the cue is impossible while
            # physics and readings match. Allow contact inside an RK4 step.
            np.testing.assert_array_equal(x[:solid["second_hit"] - 1], y[:solid["second_hit"] - 1])
