"""Fast invariant tests. No training, historical grading keys or outcome selection."""
import unittest

import numpy as np
from tier1 import graph
from tier1.obstacles import courses, ordinary, PANEL
from tier1.rivals import Attack, group, actions
from tier1.refinement import practice_id, MOTOR, Lesson
from tier1.calibrate import viable, select
from tier1.sprint import heat, Lane
from tier1.common import SEEDS, GRID


class Tests(unittest.TestCase):
    def test_graph(self):
        for name, n in (("core", 15), ("calibration", 3), ("coaches", 8),
                        ("hurdles", 69), ("running", 78), ("rewind", 1)):
            seen = set()
            for j in graph.plan(name):
                self.assertTrue(set(j["needs"]) <= seen)
                self.assertNotIn(j["name"], seen)
                seen.add(j["name"])
            self.assertEqual(len(seen), n)

    def test_layouts(self):
        for body in SEEDS:
            for i in range(9):
                options = courses(body, i)
                self.assertEqual(len(set(options)), 6)
                self.assertEqual(len({tuple(x for x, h in p) for p in options}), 1)
                self.assertEqual(len({tuple(sorted(h for x, h in p)) for p in options}), 1)
            for k in [6150714, 6150715]:
                a, b, c, d = [np.array(ordinary(body, k, x)) for x in PANEL]
                self.assertTrue(np.array_equal(d, a+(b-a)+(c-a)))
                self.assertTrue(np.all((b-a)[:, 0] == 0) and np.all((c-a)[:, 1] == 0))

    def test_new_keys(self):
        keys = [practice_id(s, i, n) for s in MOTOR for i in range(8) for n in range(20)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(min(keys) > 200000000 and max(keys)-200000001+91000000 < 99999999)

    def test_qualified_not_trivial(self):
        ref = dict(index=0, legal=[6]*6, fraction=.25, mixed=6, opportunities=22)
        self.assertTrue(viable(ref))
        self.assertIsNone(select([{**ref, "legal": [0]*6}]))
        loser = {**ref, "fraction": .55, "mixed": 5}
        self.assertEqual(ref, select([ref, loser]))

    def test_information_and_censoring(self):
        bank = dict(keys=[0], scores=np.zeros((1, 3, 9, 10)), active=np.ones((1, 9), bool),
                    sensors=np.ones((1, 9, 17), "f"))
        bank["scores"][:, :, -1, 0] = 38.
        bank["active"][0, 2:] = False
        for m in ("clock", "state"):
            g = Attack(bank, m, None)
            obs, _ = g.reset(seed=326)
            self.assertEqual(sum(obs[11:]), 0 if m == "clock" else 17)
            self.assertEqual(sum(obs[:11]), 2)
            self.assertEqual(g.step(0)[1:3], (0., False))
            self.assertEqual(g.step(0)[1:], (-1.9, True, False, {"choice": 8}))

    def test_no_warning(self):
        e = Lane("cat")
        def policy(x):
            return np.full(6, np.float32(x[17]+.031))
        for i in (0, 3, 8):
            a = heat(e, policy, 6150704, "to_moon", onset=GRID[i])
            b = heat(e, policy, 6150704, "to_moon", rival=lambda o, w, j: j == i)
            self.assertEqual(a, b)
            self.assertEqual(a["recovery"], a["at_b2"]-a["at_b"])
            self.assertEqual(a["applied"], [260, 140, 0, 0])

    def test_choice_replay(self):
        from tier1.obstacles import card, source_actor, race, ENTRANT
        from actors import actor
        for b in SEEDS:
            who = ENTRANT[b]
            seed = group(b)[0]+10000
            c = courses(b, 2)
            e = Lesson(b, card(who)["cfg"], seed, 1, "adversarial", choices=c, rival=lambda _: 4)
            o, _ = e.reset()
            act = actor(source_actor(who))
            while True:
                o, _, done, _, _ = e.step(act(o))
                if done:
                    break
            self.assertEqual(e.commits, 1)
            y = race(b, source_actor(who), card(who)["cfg"], e.key, c[4], check=True)
            for k in ("decision", "trace", "approach", "legal", "prefix", "time"):
                self.assertEqual(y[k], e.finished[0][k])


if __name__ == "__main__":
    unittest.main()
