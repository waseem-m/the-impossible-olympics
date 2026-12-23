from unittest import TestCase
import numpy as np
from academy.environment import Lesson
from clinic.visitors import CLASSROOM, ORDER, manifest, actor, sensor, blind, masks, move


class Visitors(TestCase):
    def test_native_parity_and_masks(self):
        cards = manifest()["runners"]
        for name in ORDER:
            card = cards[name]
            e, raw = (Lesson(record=True) for _ in range(2))
            e.begin("race", 423306)
            raw.begin("race", 423306)
            a, b = (sensor(lane, card["cfg"], 12) for lane in (e, raw))
            b.gates = raw.gates
            b.hits, b.contacts, b.impacts = set(), [], {}
            act = actor(CLASSROOM / card["file"])
            active = set()
            for _ in range(1500):
                x = a.obs()
                np.testing.assert_array_equal(b.obs(), x)
                for mask in masks(card["cfg"])[1:]:
                    y = blind(a, x, mask)
                    assert y.shape == x.shape
                    flags = {}
                    for term in mask:
                        attr = "preview" if term == "range_preview" else term
                        flags[attr] = getattr(a, attr)
                        setattr(a, attr, False)
                    np.testing.assert_array_equal(y, a.obs())
                    if len(mask) == 1 and not np.array_equal(x, y):
                        active.add(mask)
                    for attr, value in flags.items():
                        setattr(a, attr, value)
                u = act(x)
                move(e, a, u)
                b.data.ctrl[:] = u
                b._move()
                b.t += 1
                self.assertEqual(a.passages, b.passages)
                if e.stop and e.stop % 4:
                    break
                np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
                np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
                if e.stop:
                    break
            if a.phase:
                self.assertIn(("phase",), active)
            if a.preview:
                self.assertIn(("range_preview",), active)
            if a.landing and a.passages and e.t*4 - a.passages[0][1] >= 4:
                self.assertIn(("landing",), active)
