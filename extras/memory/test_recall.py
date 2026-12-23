"""Live games must replay every movement in the independent Academy examiner."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase

import cv2 as cv
import numpy as np

from academy.exam import trial
from academy.train import sha
from arena_runtime.registry import Registry
from memory import library
from memory.recall import Desk, Test, TESTS, GROUPS, DEFAULT, FRESH, verify
from memory.display import Board, ruling


class LiveMemory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.media = os.environ.get("MEMORY_PREVIEW")
        src = os.environ.get("MEMORY_EARLY")
        if src:
            examples = []
            for arm in GROUPS[0]:
                for unit in (4,28):
                    path = Path(src)/f"{arm}-4101/{unit*3}.pt"
                    examples.append((arm,unit,path,sha(path)))
            entries = library.write_one(cls.folder,4101,examples)
            manifest = dict(group="memory",version="arena-1",entries=entries)
            (cls.folder/"manifest.json").write_text(json.dumps(manifest))
            cls.base = cls.folder
            cls.age = 28
        else:
            cls.base = library.LIBRARY
            cls.age = 128
        cls.idx = library.sections(cls.base)
        cls.roster = Registry(cls.base)
        cls.art = Board(cls.roster)
        cls.art.warm()

    def picture(self, desk, name):
        im = self.art.draw(desk)
        self.assertEqual(im.shape,(1080,1920,3))
        if self.media:
            cv.imwrite(str(Path(self.media)/(name+".jpg")),cv.resize(im,(1152,648)))
        return im.copy()

    def test_controls(self):
        d = Desk(self.roster,self.folder,Test(unit=4))
        for kw in (dict(seed=4100),dict(unit=12),dict(task="low"),dict(key=411000),
                   dict(arms=("plain","plain","coach"))):
            with self.assertRaises(ValueError):
                Test(**kw)
        for k in ("u","left","q"):
            d.key(k)
        self.assertEqual((d.card.arms,d.card.unit,d.card.seed),(GROUPS[1],28,4116))
        for i in range(18):
            d.key(str(1+i%3))
            self.assertEqual(len(set(d.card.names)),3)
        d.key("r")
        self.assertIn(d.card.key,FRESH)
        d.key("d")
        self.assertEqual(d.card.key,DEFAULT)
        self.picture(d,"home")
        d.act(*self.art.target(1450,437))
        self.assertEqual(d.card.task,"race")
        d.key("c")
        self.assertEqual(d.card.task,"stand")

    def test_rulings_and_replay(self):
        card = Test(unit=self.age)
        d = Desk(self.roster,self.folder,card)
        with library.unpack(self.base,self.idx,card.arms,4101,[self.age]) as sources:
            for task in TESTS:
                with self.subTest(task=task):
                    d.screen = "home"
                    d.card = replace(card,task=task)
                    self.picture(d,"setup-"+task)
                    d.act(*self.art.target(1435,863))
                    self.assertEqual(d.screen,"count")
                    self.picture(d,"count-"+task)
                    d.tick(3.)
                    self.assertEqual(d.ms,0)
                    d.tick(.02)
                    self.assertEqual([l.body.t for l in d.heat.lanes],[3,3,3])
                    d.blur()
                    d.tick(1.)
                    self.assertEqual(d.ms,20)
                    d.key("space")
                    dt = (d.heat.lanes[0].body.push_t*.008 if task=="recover" else .84)
                    d.tick(dt)
                    live = self.picture(d,"live-"+task)
                    t = d.ms
                    d.tick(18.)
                    self.assertEqual(d.screen,"score")
                    d.score()
                    self.assertTrue(d.saved)
                    self.picture(d,"verdict-"+task)
                    spec, duplicate = verify(d.saved,self.roster)
                    self.assertEqual(spec,d.card)
                    for a,lane,other in zip(card.arms,d.heat.lanes,duplicate.lanes,strict=True):
                        r,b,e = trial(sources[a,self.age],task,DEFAULT)
                        self.assertEqual(lane.result,r)
                        self.assertEqual(lane.bars,b)
                        self.assertEqual(lane.record(),other.record())
                        np.testing.assert_array_equal(lane.poses,e.trace[:r["stop"]+1])
                        self.assertEqual(lane.record()["trace"],sha256(lane.poses.tobytes()).hexdigest())
                        if task!="race":
                            self.assertEqual(ruling(lane)=="Pass",bool(r["success"]))
                    d.key("s")
                    d.tick(t/250)
                    self.assertEqual(d.ms,t)
                    repeat = self.picture(d,"replay-"+task)
                    np.testing.assert_array_equal(live[370:938],repeat[370:938])
                    d.key("right")
                    self.assertEqual(d.ms,t+2)
                    d.key("space")
                    d.tick(100.)
                    self.assertEqual(d.screen,"results")
                    d.key("c")
                    self.assertEqual(d.card.task,TESTS[(TESTS.index(task)+1)%4])
                    self.assertEqual(d.screen,"home")
                    mock = self.folder/"bad.json"
                    receipt = json.loads(d.saved.read_text())
                    receipt["lanes"][1]["commands"] = "0"*64
                    mock.write_text(json.dumps(receipt))
                    with self.assertRaises(ValueError):
                        verify(mock,self.roster)
