import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from academy.environment import Lesson
from academy.export import outputs
from teacher import questions as q


class Queries(unittest.TestCase):
    def test_public_command(self):
        env = Lesson(record=True)
        for task in ("stand","recover","up","run","race","tour","low","stride"):
            obs = env.begin(task,180010000)
            self.assertEqual(q.use_still(obs),task in ("stand","recover"))

    def test_actor_and_coverage(self):
        with TemporaryDirectory() as tmp:
            src = q.extract(Path(tmp))[3301,"revisit"]
            base = q.d.means(src["rollback"])
            sample = q.sample(3301,4)
            index = sample%q.COUNT
            self.assertTrue((sample[:,:128]>=3*q.COUNT).all())
            self.assertTrue((sample[:,128:]<4*q.COUNT).all())
            self.assertTrue(((index<2048).sum(1)==128).all())
            self.assertTrue(((index>=3072).sum(1)==64).all())
            tensors = torch.randn((2,64),generator=torch.Generator().manual_seed(912))
            np.testing.assert_array_equal(q.predictions(base,tensors[:1])[0].clamp(-1.,1.).numpy(),
                                          outputs(base,tensors[0].numpy()))
            w = [v.clone().requires_grad_(j>=4) for j,v in enumerate(base)]
            moved,still = q.heads("conditional",w,base)
            self.assertIs(moved,base)
            self.assertIs(still,w)
            opt = torch.optim.Adam(w[4:],lr=.001)
            data = torch.rand((4*q.COUNT,70),generator=torch.Generator().manual_seed(276))
            data[:,18] = 0.
            q.optimize(w,base,"conditional",opt,data,sample[:4])
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(w,base)))
            data[:,18],data[:,20] = 1.,0.
            q.optimize(w,base,"conditional",opt,data,sample[:4])
            self.assertFalse(torch.equal(w[4],base[4]))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(w[:4],base[:4])))
