"""Fast synthetic and development-only correctness checks."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from . import analysis as a, courses as c, pipeline as p, statistics as s
from .files import table, data
from .judging import independently
from .venue import reset, witness
from .replication import choose
from . import controls as controls


def record(i, passes=0, group="academy", seed=1):
    return dict(
        run=f"{group}.direct.{seed}",
        group=group,
        method="direct",
        seed=seed,
        mark=i,
        decisions=32768 * i,
        actor=str(i),
        searchable="1",
    )


class Tests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(c.verify(), "4e6c4d796949a68e42eb438e6cd36a3a0d34c48256167d0a46728014bed23715")
        self.assertEqual(
            {k for _, k in c.trials("final")} & {k for _, k in c.trials("validation")}, set()
        )
        self.assertEqual(c.spring_step(384), ("cadence/long", 960))
        self.assertEqual(c.spring_step(424), ("cadence/long", 1280))
        self.assertEqual(c.spring_step(488), ("cadence/long", 1792))

    def test_immutable(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "rows.csv.gz"
            table(f, [{"x": 1}])
            table(f, [{"x": 1}])
            self.assertEqual(data(f), [dict(x="1")])
            with self.assertRaises(FileExistsError):
                table(f, [{"x": 2}])

    def test_selection(self):
        marks = [record(i) for i in reversed(c.GRID)]
        roles, info = p.curves(marks, {str(i): int(i in (24, 48)) * 24 for i in c.GRID})
        r = {v["role"]: v["mark"] for v in roles}
        self.assertEqual(r, dict(last=384, matched=384, best9=48, best=24))
        self.assertEqual(info[1]["area"], 0.125)
        with self.assertRaises(KeyError):
            p.curves(marks[1:], {str(i): 1 for i in c.GRID})

    def test_signs(self):
        self.assertEqual(s.flips([1, 1, 1, 1]), 0.125)
        self.assertEqual(s.flips([0, 0, 0]), 1.0)
        self.assertEqual(s.holm(dict(a=0.05, b=0.01, c=0.025)), dict(a=0.05, b=0.03, c=0.05))
        self.assertEqual(s.duel([0, 3, 3, 4, 4, 0], [1, 0, 3, 3, 5, 0]).tolist(), [-1, 1, 0, -1, 1, 0])
        self.assertEqual(s.crossed(np.ones((8, 9)), "identity"), (1, 1, 1))
        x = s.crossed(np.arange(12).reshape(3, 4), "grid", 500)
        self.assertLess(x[1], 5.5)
        self.assertGreater(x[2], 5.5)

    def test_clustering(self):
        rows = []
        obs = {}
        for seed in (1, 2, 3):
            for rep in range(4):
                k = str(seed * 10 + rep)
                rows.append(dict(seed=k, root="seed-" + str(seed), actor=k, group="repeat"))
                obs[k] = np.full((1, 3, 5, 20), rep if seed == 1 else 0.0)
        key, x = a.stack(rows, obs)
        self.assertEqual(len(key), 3)
        self.assertEqual(x.shape, (3, 4, 1, 3, 5, 20))
        self.assertEqual(list(a.parts(x[..., 0]))[3][1][0, 0], 1.5)
        self.assertEqual(len(a.PAIRS), 14)

    def test_screen(self):
        rows = [
            dict(group=g, method=name, seed=k, family="academy", category="eligible", use=0)
            for g in ("double", "academy")
            for name in ("ramp", "direct")
            for k in range(8)
        ]
        choose(rows)
        self.assertEqual(
            [(r["seed"], r["method"], r["group"]) for r in rows if r["use"]],
            [(k, "direct", "academy") for k in range(6)],
        )

    def test_resolution(self):
        e = reset("standard", c.BASE["development"])
        e.stop = 8
        e.trace[:9] = e.trace[0]
        e.trace[5, 2] = 1.0
        self.assertEqual(independently(e)["fall"], 5)
        self.assertEqual(independently(e)["stop"], 5)
        self.assertTrue(abs(e.trace[8, 2]) < 1)
        stamps = [witness(reset(p, c.BASE["development"])) for p in c.PANELS]
        self.assertEqual(len({x["model"] for x in stamps}), 3)
        for field in ("qv", "initial", "mechanics", "collisions"):
            self.assertEqual(len({x[field] for x in stamps}), 1)

    def test_mask_and_paired_streams(self):
        from . import factorial as f

        before = []
        for arm in f.SCHEDULES:
            for mode in f.MODES:
                m, _ = f.build(5901, arm, mode)
                before.append(f.fingerprint(m.policy))
                z = m.env.reset()
                self.assertEqual(z.shape, (16, 477))
                self.assertEqual(not z[:, 64:].any(), mode == "original" or arm == "sequential")
                obs = torch.from_numpy(z)
                with torch.no_grad():
                    y = m.policy.get_distribution(obs).distribution.mean.clone()
                    obs[:, 64:] = torch.randn_like(obs[:, 64:])
                    other = m.policy.get_distribution(obs).distribution.mean
                    torch.testing.assert_close(y, other, rtol=0, atol=0)
                m.env.close()
        self.assertEqual(len(set(before)), 1)

    def test_tether(self):
        from . import factorial as f

        m, _ = f.build(5901, "direct", "full")
        guide = {k: v.clone() for k, v in m.policy.state_dict().items()}
        self.assertEqual(controls.tether(m.policy, guide).item(), 0.0)
        guide["action_net.bias"][0] += 2
        m.policy.zero_grad()
        x = controls.tether(m.policy, guide)
        x.backward()
        self.assertAlmostEqual(x.item(), 2.0)
        self.assertAlmostEqual(m.policy.action_net.bias.grad[0].item(), -2.0)
        self.assertIsNone(m.policy.value_net.weight.grad)
        m.env.close()


if __name__ == "__main__":
    unittest.main()
