"""Run on CPU, with fresh synthetic training streams and no exam starts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from memory.train import (
    BATCH, STREAMS, SLOTS, UPDATES, REMIND, STEPS, Learner, Practice,
    Memory, rate, model_kwargs, discrepancy, fingerprint,
)


def tiny(cls, path, weight):
    seed = 4987
    env = DummyVecEnv([lambda i=i: Practice(["stand"], seed, i, 2) for i in range(STREAMS)])
    settings, net = model_kwargs(seed)
    model = cls("MlpPolicy", env, learning_rate=rate(1.), policy_kwargs=net, **settings)
    with (path / "status").open("w") as f:
        if isinstance(model, Learner):
            torch.save(model.policy.state_dict(), path / "0.pt")
            model.file = f
            model.configure(seed, ["stand", "recover"], "test", weight, path, csv.writer(f), 0.)
            model.boundary = model.begin = 4
        model.learn(BATCH * 7)
    env.close()
    return model


class MemoryTest(unittest.TestCase):
    def test_plain_matches_original_and_coach_has_an_effect(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            base = tiny(PPO, path, 0)
            plain = tiny(Learner, path, 0)
            coach = tiny(Learner, path, 3.)
        self.assertEqual(fingerprint(base.policy), fingerprint(plain.policy))
        self.assertNotEqual(fingerprint(base.policy), fingerprint(coach.policy))
        for m in [plain, coach]:
            self.assertEqual(m.cache.initial, fingerprint(m.cache.teacher))
            self.assertEqual(m.cache.reads, 3 * STEPS * REMIND)
            self.assertTrue(all(p.grad is None for p in m.cache.teacher.parameters()))
        self.assertEqual(plain.cache.initial, coach.cache.initial)
        self.assertEqual(plain.cache.states, coach.cache.states)
        self.assertEqual(plain.cache.draws.digest(), coach.cache.draws.digest())
        self.assertTrue(torch.equal(plain.cache.bank, coach.cache.bank))

    def test_anchors_and_draw_stream(self):
        actor = torch.nn.Linear(64, 6)
        x = np.zeros((128, 16, 64), np.float32)
        x[:, :, 18] = 1
        for recent in [False, True]:
            memory = Memory(17, 2., recent)
            for _ in range(4):
                memory.capture(x)
            memory.seal(actor)
            with torch.no_grad():
                actor.bias.add_(1.)
            rng = torch.get_rng_state()
            states, targets = memory.draw(actor)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(targets.requires_grad)
            value = discrepancy(actor(states[0]), targets[0])
            self.assertAlmostEqual(value.item(), 0. if recent else 3., places=5)
        with self.assertRaises(AssertionError):
            memory.capture(np.zeros_like(x))

    def test_full_rate(self):
        self.assertEqual(rate(1 - 192 * UPDATES / (SLOTS * UPDATES)), .00022)
        self.assertEqual(rate(0), .00004)


class Schedules(unittest.TestCase):
    def test_late_changes_only_placement(self):
        from collections import Counter
        from memory.train import curriculum
        for seed in range(4101, 4117):
            orig, _ = curriculum("plain", seed)
            late, marks = curriculum("late", seed)
            rev, _ = curriculum("review", seed)
            self.assertEqual(Counter(orig), Counter(late))
            self.assertEqual(Counter(orig), Counter(rev))
            self.assertEqual(late[:9], ["stand"] * 9)
            self.assertEqual(late[9:-15], orig[12:-12])
            self.assertEqual(late[-15:], ["stand"] * 3 + ["race"] * 12)
            self.assertTrue({9, 33, 81, 105, 153, 189, 369, 372, 384} <= marks)
            proof = orig.copy()
            for _ in range(3):
                proof.insert(-12, proof.pop(9))
            self.assertEqual(proof, late)
