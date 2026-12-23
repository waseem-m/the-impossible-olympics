import unittest
from pathlib import Path
import tempfile

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from actors import actor
from academy.exam import trial
from academy.projection import Students
from academy.train import STREAMS
from clinic import sight
from clinic.approach import Peer, bonus
from clinic.train import Recipe, start_model
from extra_meet import CLASSROOM


class Signal(unittest.TestCase):
    def test_penalties(self):
        peak = bonus(4.14,0,False,False,False)
        self.assertAlmostEqual(peak,2.8)
        self.assertLess(bonus(9.,0,False,False,False),peak)
        self.assertAlmostEqual(bonus(4.14,1,True,False,False),1022.8)
        self.assertAlmostEqual(bonus(4.14,0,False,True,True),-457.2)

    def test_motion(self):
        with Students(seed=3301) as bank,tempfile.TemporaryDirectory() as tmp:
            original,proof = bank.source("academy",128)
            env = DummyVecEnv([lambda i=i: Peer(1,64117,i,"full",True) for i in range(STREAMS)])
            model,_ = start_model(env,Recipe(),64117)
            sight.install(model,original,proof)
            copy = Path(tmp)/"new.pt"
            torch.save(model.policy.state_dict(),copy)
            act = sight.predict(copy)
            row,regions,old = trial(original,"race",427000)
            for mode in sight.VIEWS:
                r,b,q = sight.race(mode,act,427000)
                self.assertEqual([r[k] for k in row],list(row.values()))
                self.assertEqual(b,regions)
                np.testing.assert_array_equal(q,old.trace[:row["stop"]+1])
            env.close()

    def test_range(self):
        a,b = sight.Track(427001,"preview"),Peer(1,427001,1,"full",False)
        obs = b.begin("race",427001)
        cfg = sight.visitor()
        teacher = actor(CLASSROOM/cfg["file"])
        early = landed = False
        while not a.e.stop:
            x,z = a.obs()
            np.testing.assert_array_equal(obs[:64],x[:64])
            np.testing.assert_array_equal(obs[64:],z)
            np.testing.assert_array_equal(x[64:][sight.LAND],z[sight.LAND])
            np.testing.assert_array_equal(x[64:][sight.PRE],z[sight.PRE])
            self.assertFalse(np.any(x[64:141]) or np.any(x[163:333]))
            early |= bool(z[sight.PRE].any())
            landed |= bool(z[sight.LAND].any())
            u = teacher(z)
            a.step(u)
            obs,_,_,_,_ = b.step(u)
            np.testing.assert_array_equal(a.e.data.qpos,b.data.qpos)
            self.assertEqual(a.r.passages,b.reader.readout.passages)
        self.assertTrue(early and landed)

    def test_contact_cut(self):
        keep,reset = (Peer(1,81,2,"original",line) for line in (False,True))
        for e in (keep,reset):
            e.begin("race",427002)
            e.hits.add(0)
        zero = np.zeros(6,dtype=np.float32)
        _,_,end,_,_ = keep.step(zero)
        self.assertFalse(end)
        _,_,end,cut,_ = reset.step(zero)
        self.assertTrue(end)
        self.assertFalse(cut)
        np.testing.assert_array_equal(keep.data.qpos,reset.data.qpos)
