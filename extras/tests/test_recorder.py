"""Evaluation-only sensor changes work on all course generators and every hurdle."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import measure
from practice import ROOT
from running import Run


class Gauge(unittest.TestCase):
    def test_inference_constants_match_one_bar_interventions(self):
        for g in ("order/catshuffle1","order/walkshuffle1","clock/steady","spacing/read0","flying/gauge"):
            cfg=json.loads((ROOT/"design"/(g.split("/")[0]+".json")).read_text())[g]
            clean=Run(cfg)
            for cm in (12,26,40):
                clean.reset(options={"key":91005,"height":"varied"})
                fixed=Run(dict(cfg,constant_cm=cm))
                with self.assertRaises(ValueError):
                    fixed.reset(seed=4)
                fixed.reset(options={"key":91005,"height":"varied"})
                self.assertEqual(clean.bars,fixed.bars)
                np.testing.assert_array_equal(clean.data.qpos,fixed.data.qpos)
                for i,(x,h) in enumerate(clean.bars):
                    clean.next=fixed.next=i
                    clean.test_gate=i
                    clean.cue=cm/100
                    for gap in (4.,3.5,.4,-.5):
                        for env in (clean,fixed):
                            env.data.qpos[0]=env.x0+x-gap
                        np.testing.assert_array_equal(fixed.obs(),clean.obs())
                fixed.close()
            if cfg.get("bar_order"):
                with self.assertRaises(AssertionError):
                    Run(dict(cfg,range_only=True))
            else:
                # The earlier middle-height assessment used a range-only
                # training variant. The observation still agrees bitwise.
                a,b=Run(dict(cfg,constant_cm=26)),Run(dict(cfg,range_only=True))
                for e in (a,b):
                    e.reset(options={"key":91005,"height":"varied"})
                    e.data.qpos[0]+=e.bars[0][0]-1.2
                np.testing.assert_array_equal(a.obs(),b.obs())
                a.close()
                b.close()
            clean.close()

    def test_config_only_selects_the_reported_height(self):
        with tempfile.TemporaryDirectory() as dest, patch.object(measure,"OUT",Path(dest)):
            raw=dict(task="walk",bar_order="shuffle",high=True)
            (Path(dest)/"config.json").write_text(json.dumps({"cfg":raw}))
            for name,value in [("fixed",26),("tall",40),("low",12)]:
                p,cfg=measure.spec("walk",name+"-gauge/demo")
                self.assertEqual(raw|{"constant_cm":value},cfg)
                self.assertEqual(p,Path(dest)/"demo.pt")
                with self.assertRaises(ValueError):
                    measure.spec("walk",name+"-gauge/tall-gauge/demo")

