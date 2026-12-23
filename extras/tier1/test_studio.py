"""No grading keys. Live decisions, frozen replay, start separation and native solver parity."""
from types import SimpleNamespace
import ctypes
import os
import unittest

import numpy as np

from tier1.meet import Meet, ticket, FIRST
from tier1.portable import HOME


class Booth(unittest.TestCase):
    def test_keys(self):
        for n in (0, FIRST-1, 70000000):
            with self.assertRaises(ValueError):
                ticket("cat", "teacher", key=n)
        with self.assertRaises(ValueError):
            ticket("biped", "teacher")
        with self.assertRaises(ValueError):
            ticket("cat", "teacher", "to_moon")

    def test_close_finish(self):
        # Awards use adjudicated frame times. Disqualification has no rank.
        x = SimpleNamespace(ticket=SimpleNamespace(running=False))
        for times, winners in [((2, 3, 2), [0, 2]), ((None, None, None), []),
                               ((None, 4, 5), [1])]:
            x.lanes = [SimpleNamespace(stop=1, summary=dict(legal=t is not None, time=t)) for t in times]
            self.assertEqual(Meet.result(x), winners)

    def test_recorded_teacher(self):
        from tier1.classroom import Studio
        x = Studio(ticket("cat", "teacher"))
        x.key("2")
        x.key("space")
        self.assertEqual(x.vote, 1)
        self.assertEqual(x.state, "count")
        self.assertTrue(all(e.used == 0 for e in x.race.lanes))
        x.tick(2.65)
        x.key("space")
        n = x.race.ms
        self.assertIn(n, (399, 400))
        x.key("m")
        self.assertFalse(any(u.override for u in x.race.lanes))
        x.tick(2.)
        self.assertEqual(x.race.ms, n)
        x.key("s")
        x.key("3")
        x.key("space")
        x.tick(4.)
        self.assertAlmostEqual(x.race.ms, n+1000, delta=1)
        x.key("s")
        x.tick(30.)
        self.assertEqual(x.state, "result")
        proof = x.race.certify()
        self.assertEqual(proof["winners"], [2])
        self.assertEqual([round(e.summary["metres"]) for e in x.race.lanes], [80, 50, 80])
        x.key("r")
        x.tick(3.)
        x.key("left")
        self.assertEqual(x.elapsed, 2500.)
        x.key("i")
        self.assertEqual(x.race.ms, x.race.end)
        self.assertEqual(x.race.result(), [2])
        x.key("q")
        self.assertEqual(x.state, "menu")

    def test_timing_and_laws(self):
        for body in ("cat", "biped"):
            if not (HOME/(body+"-running")/"manifest.json").exists():
                self.skipTest("Run after both sealed running cohorts are packed")
            for game, manual in (("schools", False), ("schools", True), ("timing", False)):
                try:
                    t = ticket(body, game)
                except ValueError:
                    if game == "timing":
                        continue
                    raise
                r = Meet(t)
                for ms in range(0, 2900, 23):
                    r.advance(ms)
                    if manual and ms in (230, 529, 1012, 1794):
                        r.change({230: 1, 529: 2, 1012: 3, 1794: None}[ms])
                r.advance(t.end)
                r.certify()
                for lane in r.lanes:
                    if manual:
                        self.assertEqual(lane.override[0][0] % lane.period, 0)
                    self.assertTrue(np.isfinite(lane.pose(580)).all())
                    self.assertEqual(lane.pos(t.end), lane.summary["metres"])

    def test_course_rival(self):
        for body in ("cat", "biped"):
            if not (HOME/(body+"-living")/"manifest.json").exists():
                self.skipTest("Run after the two hurdle cohorts are packed")
            r = Meet(ticket(body, "jump", "opponent"))
            for i in range(0, 1000, 25):
                r.advance(i)
            r.change(2)
            self.assertTrue(all(not u.override for u in r.lanes))
            r.advance(r.ticket.end)
            r.certify()
            for u in r.lanes:
                self.assertIn(u.order, range(6))
                self.assertEqual(u.bars(0), ())
                if u.reveal is not None:
                    self.assertEqual(u.bars(u.reveal), u.plan)

    @unittest.skipUnless(os.getenv("SDL_VIDEODRIVER") == "dummy", "Use SDL dummy for isolated checks")
    def test_dummy_display(self):
        from tier1.classroom import Studio, Screen
        x = Studio(ticket("cat", "teacher"))
        screen = Screen()
        try:
            screen.show(x.frame())
            x.click(900, 530)
            self.assertEqual(x.vote, 0)
            x.click(1400, 889)
            screen.show(x.frame())
            x.tick(2.3)
            screen.show(x.frame())
            left, scale = x.film.view(0)
            self.assertEqual(scale, 48.)
            self.assertAlmostEqual(-left*scale/1920., .2)
            # Exercise the actual SDL key decoder in addition to controller calls.
            raw = (ctypes.c_uint32*16)()
            raw[0], raw[5] = 0x300, 32
            self.assertEqual(screen.dll.SDL_PushEvent(ctypes.byref(raw)), 1)
            self.assertIn(("key", "space"), list(screen.events()))
            x.key("3")
            x.tick(.3)
            screen.show(x.frame())
            x.tick(30.)
            screen.show(x.frame())
        finally:
            screen.close()


if __name__ == "__main__":
    unittest.main()
