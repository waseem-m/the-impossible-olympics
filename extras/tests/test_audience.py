"""The audience never sees an altered prefix or changes an already read bar."""
import copy
import unittest

import numpy as np

from crowd_call import Vote, DifferentPrefix, same_prefix, hidden, verify_votes
from extra_meet import Race, Ticket, entrant, replay
from tests.evidence import recorded


class Audience(unittest.TestCase):
    def test_ineligible_courses(self):
        for t in [Ticket("cat", seconds=40), Ticket("pool"), Ticket("leg")]:
            with self.assertRaises(ValueError):
                Vote(t)

    @recorded
    def test_late_response_not_allowed(self):
        t = Ticket("cat")
        runner = entrant("Cat", "Height", "cat", "adaptive1/jump/1280")
        r = Race(t, [runner]*3)
        self.addCleanup(r.close)
        v = Vote(t)
        # A single slow display frame must not pass the prompt.
        self.assertLess(v.advance(r, 20.), 20.)
        self.assertTrue(v.waiting)
        self.assertTrue(hidden(r, 0))
        self.assertGreater(v.gap, 3.6)
        self.assertLessEqual(v.gap, 5.2)
        self.assertEqual(v.advance(r, 20.), r.clock)
        r.advance(r.clock+1.)
        self.assertFalse(hidden(r, 0))
        with self.assertRaises(DifferentPrefix):
            v.confirm(r)

    @recorded
    def test_change_reading_keep_shape_and_replay(self):
        t = Ticket("cat", first_x=8.5, lab=3)
        runner = entrant("Cat", "Height", "cat", "adaptive1/jump/1280")
        race = Race(t, [runner]*3)
        self.addCleanup(race.close)
        vote = Vote(t)
        for k in range(400):
            vote.advance(race, (k+1)*.0333333)
            if vote.waiting:
                break
        self.assertTrue(vote.waiting)
        self.assertAlmostEqual(race.clock, race.decisions*race.dt, places=12)
        self.assertEqual(Vote.click(915, 265), "l")
        self.assertEqual(Vote.click(1680, 256), "space")
        self.assertIsNone(Vote.click(824, 255))
        vote.key("l", race)
        vote.key("up", race)
        self.assertEqual(vote.selected, 13)
        new = vote.confirm(race)
        self.addCleanup(new.close)
        self.assertEqual([l.e.cue for l in new.lanes], [.12, .13, .4])
        self.assertEqual([l.mask[0] for l in new.lanes], [(8.5, .4)]*3)
        for a, b in zip(race.lanes, new.lanes):
            np.testing.assert_array_equal(a.q, b.q)
            self.assertEqual(a.digest.digest(), b.digest.digest())
        vote.advance(new, 20.)
        data = new.record()
        proof = vote.record()
        check = replay(data, new.rows)
        self.addCleanup(check.close)
        self.assertEqual(check.record(), data)
        self.assertEqual(verify_votes(data, proof, new.rows), 1)
        for key in ("seconds", "gap_m", "decision"):
            fake = copy.deepcopy(proof)
            fake["votes"][0][key] += 1
            with self.assertRaises(ValueError):
                verify_votes(data, fake, new.rows)
        with self.assertRaises(ValueError):
            verify_votes(data, dict(proof, votes=[]), new.rows)

    @recorded
    def test_tampered_prefix_keeps_original(self):
        t = Ticket("cat", lab=1, bar=2)
        runner = entrant("Cat", "Height", "cat", "adaptive1/jump/1280")
        r = Race(t, [runner]*3)
        self.addCleanup(r.close)
        v = Vote(t)
        v.advance(r, 20.)
        self.assertTrue(v.waiting)
        self.assertEqual(v.queue, [1])
        v.key("h", r)
        q = r.lanes[1].q[2][4]
        r.lanes[1].q[2][4] += .0001
        self.assertIs(v.key("space", r), r)
        self.assertIn("failed", v.message)
        self.assertEqual(v.history, [])
        self.assertEqual(r.ticket, t)
        r.lanes[1].q[2][4] = q
        s = Race(t, r.rows)
        self.addCleanup(s.close)
        s.advance(r.clock)
        same_prefix(r, s)
        s.lanes[1].actions[2][1] += .001
        with self.assertRaises(DifferentPrefix):
            same_prefix(r, s)

    def test_layout_is_written_only_at_vote_and_remains_physical(self):
        t = Ticket("cat", first_x=12, layout=(38, 42, 30, 12, 26, 40, 18))
        rows = [entrant(k,"Earth or changing","cat",k) for k in ("Blitz","Atlas","Jolt")]
        r = Race(t, rows)
        self.addCleanup(r.close)
        v = Vote(t)
        v.advance(r, 19.)
        v.key("l", r)
        self.assertEqual(r.ticket, t)
        self.assertTrue(all(l.mask[0][1] == .38 for l in r.lanes))
        new = v.confirm(r)
        self.addCleanup(new.close)
        self.assertEqual(new.ticket.layout, (12, *t.layout[1:]))
        for a,b in zip(r.lanes,new.lanes):
            self.assertEqual(b.mask[0], (12., .12))
            self.assertEqual(a.mask[1:], b.mask[1:])
            idx = b.m.geom("gate0").id
            self.assertEqual(b.m.geom_size[idx,2]+b.m.geom_pos[idx,2], .12)
            self.assertTrue(b.m.geom_contype[idx] or b.m.geom_conaffinity[idx])
            np.testing.assert_array_equal(a.q, b.q)
            np.testing.assert_array_equal(a.d.qvel, b.d.qvel)
        self.assertEqual(v.queue, list(range(1, 7)))
