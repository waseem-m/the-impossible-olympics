"""Audience decisions, hidden cues, clock boundaries and exact live matches."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np
import torch

from rival import duel as d, stadium, live_test, track as t


class Game(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        torch.set_num_threads(1)

    def test_queue(self):
        self.assertEqual([d.next_slot(k) for k in (0,500,501,699,700,4500)],[0,0,1,1,1,20])
        for j,v in enumerate(d.TIMES):
            self.assertEqual(d.next_slot(v),j)
            self.assertEqual(d.next_slot(v-10),j)
            if j<20:
                self.assertEqual(d.next_slot(v+10),j+1)
        for tick in (-1,4501):
            self.assertRaises(ValueError,d.next_slot,tick)
        for item in (dict(key=373003),dict(seed=7100),dict(runner="cat"),dict(key=374000)):
            self.assertRaises(ValueError,d.Card,**item)

    def test_independent(self):
        for name,when,seed in (("leg",0,7101),("all",2410,7112),("leg",None,7102)):
            c = d.Card(name,seed,d.DEFAULT+seed-7100)
            h = d.Match(c)
            if when is not None:
                h.advance(when)
                self.assertTrue(h.announce())
                self.assertFalse(h.announce())
            h.advance(d.END)
            self.assertFalse(h.announce())
            result = h.record()
            audience,bot = result["lanes"]
            j,trace,x,r = live_test.play(c.runner,c.key,"state",d.rule(c.seed))
            self.assertEqual((j,trace,x,r),tuple(bot[k] for k in ("assigned","trace","metres","recovery")))
            self.assertEqual(audience["assigned"],d.next_slot(when) if when is not None else 20)
            for row,lane in zip((audience,bot),h.lanes,strict=True):
                summary,_,_,ref,poses = t.simulate(c.runner,c.key,row["assigned"],True)
                np.testing.assert_array_equal(poses,lane.poses[:lane.last+1])
                self.assertEqual(row["trace"],ref)
                self.assertEqual([row[k] for k in ("metres","survived","steps","weak","recovery")],list(summary[:5]))
            self.assertEqual(result,d.repeat(result).record())
            bad = deepcopy(result)
            bad["lanes"][1]["motors"] = "0"*64
            self.assertRaises(ValueError,d.repeat,bad)

    def test_hidden(self):
        # A different computer, even one choosing the first slot, may never change the
        # picture shown to the human still deciding. Both lanes actually run.
        image = stadium.Booth(None)
        with TemporaryDirectory() as temp:
            desks = [d.Desk(d.Card(),Path(temp)) for _ in range(2)]
            for i,desk in enumerate(desks):
                desk.start()
                desk.match.lanes[1].actor = lambda x,yes=i: yes
                desk.tick(3.)
                desk.tick(5.)
            self.assertNotEqual(*(q.match.lanes[1].j for q in desks))
            self.assertNotEqual(*(q.match.lanes[1].body.x for q in desks))
            np.testing.assert_array_equal(*(image.draw(q).copy() for q in desks))

    def test_window(self):
        target = os.environ.get("DUEL_FRAMES")
        out = Path(target) if target else None
        if out:
            out.mkdir(parents=True,exist_ok=False)
        ui = stadium.Booth(None)
        with TemporaryDirectory() as tmp:
            desk = d.Desk(d.Card(),out or Path(tmp))
            def frame(label):
                picture = ui.draw(desk)
                self.assertEqual(picture.shape,(1080,1920,3))
                if out:
                    self.assertTrue(cv.imwrite(str(out/(label+".jpg")),cv.resize(picture,(1280,720))))
            desk.key("left")
            self.assertEqual(desk.card.seed,7112)
            desk.key("right")
            desk.key("r")
            self.assertNotEqual(desk.card.key,d.DEFAULT)
            desk.key("d")
            frame("a")
            desk.act(*ui.target(1670,879))
            frame("b")
            desk.tick(3.)
            desk.tick(4.54)
            frame("c")
            self.assertTrue(desk.match.can_act)
            desk.blur()
            desk.tick(7.)
            frame("d")
            self.assertEqual(desk.ms,4540)
            desk.key("p")
            frame("e")
            desk.act(*ui.target(1440,795))
            self.assertEqual(desk.match.target,9)
            desk.tick(.3)
            frame("f")
            desk.tick(4.5)
            frame("g")
            desk.tick(20.)
            self.assertEqual(desk.screen,"score")
            desk.score()
            self.assertEqual(json.loads(desk.saved.read_text()),desk.result)
            frame("h")
            desk.key("s")
            desk.tick(7.)
            self.assertEqual(desk.ms,1740)
            desk.key("right")
            self.assertEqual(desk.ms,1742)
            desk.key("left")
            self.assertEqual(desk.ms,1740)
            desk.key("space")
            frame("i")
            desk.tick(100)
            desk.key("c")
            desk.key("c")
            self.assertEqual(desk.card.runner,"all")
            desk.key("space")
            desk.tick(3.)
            desk.tick(9.08)
            frame("j")
            self.assertFalse(desk.match.can_act)
            desk.key("escape")
            self.assertFalse(desk.close)
            desk.key("escape")
            self.assertTrue(desk.close)


if __name__=="__main__":
    unittest.main()
