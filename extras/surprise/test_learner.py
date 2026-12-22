import unittest

import numpy as np
import torch as t
from . import learner as l, course as c


class LearnerTests(unittest.TestCase):
    def test_initial_and_no_side_channel(self):
        b = c.environment()
        x = c.reset(b, 9500003, c.plan("leg", 9500003))
        visible = c.body(x)
        hist = l.History(visible)
        actor = l.setup(7)[0]
        with t.no_grad():
            for w in (2, 3, 0, 1):
                b.world(w)
                obs = b.obs()
                np.testing.assert_array_equal(c.body(obs), visible)
                pred = l.candidates(visible)
                np.testing.assert_array_equal(pred[w].clamp(-1, 1).numpy(), c.actor(c.PARENT)(obs))
                y = actor(t.from_numpy(visible), t.from_numpy(hist.frames))
                np.testing.assert_array_equal(l.combine(pred, y).clamp(-1, 1).numpy(), c.actor(c.PARENT)(x))
                tag = t.nn.functional.one_hot(t.tensor(w), 4)[1:]
                t.testing.assert_close(l.combine(pred, tag), pred[w], atol=5e-7, rtol=0)
        b.close()

    def test_kl_and_ordinary_ppo(self):
        n = 64
        g = t.Generator().manual_seed(4701)
        p = t.randn((n, 4, 6), generator=g)
        sigma = l.source()["log_std"].exp()
        w = t.randn((n, 3), generator=g, requires_grad=True)
        m = l.combine(p, w)
        u = (m.detach() + sigma * t.randn(m.shape, generator=g))
        old = l.logp(m.detach(), sigma, u)
        adv = t.randn(n, generator=g)
        law = t.arange(n) % 4
        loss, metrics = l.losses("ppo", p, w, law, adv, old, u, sigma)
        alt, _ = l.losses("ppo", p, w, (law + 1) % 4, adv, old, u, sigma)
        pg = t.autograd.grad(loss, w)[0]
        t.testing.assert_close(pg, t.autograd.grad(alt, w)[0], rtol=0, atol=0)
        self.assertGreater(pg.abs().sum(), 0)
        teacher = t.distributions.Normal(p[t.arange(n), law], sigma)
        student = t.distributions.Normal(m, sigma)
        ref = t.distributions.kl_divergence(teacher, student).sum(1).mean()
        t.testing.assert_close(metrics[1], ref)
        t.testing.assert_close(old, student.log_prob(u).sum(1), rtol=1e-4, atol=1e-5)
        self.assertEqual(metrics[3].item(), 0.)

    def test_gae_no_bootstrap_after_stop(self):
        v = t.tensor([[2.], [5.], [-1.]])
        a = l.gae(t.ones_like(v), v, t.tensor([2.]), t.tensor([[0.], [1.], [0.]]))
        self.assertAlmostEqual(a[1].item(), -4.)
        self.assertAlmostEqual(a[0].item(), -1 + 5*l.GAMMA - 4*l.GAMMA*l.LAMBDA, places=5)
        self.assertAlmostEqual(a[2].item(), 2+2*l.GAMMA, places=5)

    def test_engineering_update(self):
        runner = l.Practice(9501)
        trainer = l.setup(9501)
        batch = runner.collect(*trainer[:2], steps=32)
        runner.close()
        # Reset memory contains no information from the preceding trial.
        self.assertFalse(batch[1][:l.LANES].any())
        self.assertTrue(batch[1][l.LANES:, -1, :].any())
        a, v = trainer[:2]
        t.testing.assert_close(l.logp(l.combine(batch[2], a(*batch[:2])),
                                     runner.sigma, batch[3]), batch[4])
        stats = l.update("ppo", batch, *trainer)
        self.assertLess(stats["clip"], 1)
        self.assertTrue(np.isfinite(stats["vf"]))

    def test_scenario_balance(self):
        for lane in range(8):
            group = [l.scenario(9502, lane, i) for i in range(3)]
            self.assertEqual(sorted(q[1][1][1] for q in group), [1, 2, 3])
            self.assertTrue(all(k > 10**7 and len(s) == 3 for k, s in group))
