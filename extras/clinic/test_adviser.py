import json
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from academy.train import sha
from clinic import adviser as a, approach as p, sight
from clinic.train import name


def check(root):
    pairs = []
    for mode in a.METHODS:
        folder = root/"adviser-check"/name("academy",3303,mode+"-preview")
        doc = json.loads((folder/"complete.json").read_text())
        assert doc["marks"]["1"] == sha(folder/"1.pt")
        assert doc["steps"]==doc["queries"]==5*a.ROWS
        assert doc["optimizer"]==5*a.STEPS
        pairs.append(doc)
    assert pairs[0]["marks"]["1"] == pairs[1]["marks"]["1"]
    assert pairs[0]["marks"]["2"] != pairs[1]["marks"]["2"]
    ref = []
    for strategy in p.ARMS:
        folder = root/"sight-check"/name("academy",3303,strategy)
        doc = json.loads((folder/"complete.json").read_text())
        ref.append(doc["marks"]["0"])
        assert doc["marks"]["0"] == sha(folder/"0.pt")
        assert doc["steps"] == 32768 and doc["optimizer"] == 896
    assert len(set(ref)) == 1
    # Different serialization (PPO stores both the actor and critic).
    left = sight.predict(root/"adviser-check"/name("academy",3303,"demo-preview")/"0.pt")
    right = sight.predict(folder/"0.pt")
    for x in np.random.default_rng(4553).normal(size=(100,sight.WIDTH)).astype(np.float32):
        np.testing.assert_array_equal(left(x),right(x))
    print("Six starts equal. Assisted and unassisted means agree. Assisted methods diverge after round one.")


class Assisted(TestCase):
    def test_schedule(self):
        self.assertEqual([a.mix("query",k) for k in range(1,7)],[1,.75,.5,.25,0,0])
        self.assertTrue(all(a.mix("demo",k)==1. for k in range(1,33)))
        self.assertEqual(a.rate(1),a.rate(16))
        self.assertAlmostEqual(a.rate(32),.0001)
        self.assertLess(a.rate(17),a.rate(16))
        self.assertGreaterEqual(min(a.start(3302,k,0) for k in range(1,33)),10_000_000)
        self.assertEqual(a.STEPS*a.MINI,7*a.ROWS)

    def test_no_future_samples(self):
        for k in (1,2,32):
            idx = a.indices(np.random.default_rng(121),k)
            self.assertGreaterEqual(idx.min().item(),0)
            self.assertLess(idx.max().item(),k*a.ROWS)
            self.assertGreaterEqual(idx[:,:a.MINI//2].min().item(),(k-1)*a.ROWS)

    def test_teacher_and_student_are_separate(self):
        from actors import actor
        from extra_meet import CLASSROOM
        from academy.projection import Students
        folder = CLASSROOM/sight.visitor()["file"]
        teacher = actor(folder)
        original = sha(folder)
        with Students(seed=3301) as bank:
            model = a.pupil(*bank.source("academy",128))
        x = sight.Track(a.start(3301,1,0),"preview")
        obs,z = x.obs()
        y = torch.from_numpy(teacher(z))[None]
        pred = sight.policy(model,torch.from_numpy(obs)[None])
        (pred-y).square().mean().backward()
        self.assertEqual(len(model),6)
        self.assertTrue(model[sight.FIRST].grad[:,64:].abs().sum()>0)
        self.assertEqual(original,sha(folder))
        self.assertFalse(y.requires_grad)


if __name__=="__main__":
    import sys
    check(Path(sys.argv[1]))
