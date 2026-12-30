import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from earth_dx import experiment as dx
from tier1.lane import Lane


class ExperimentTests(unittest.TestCase):
    def test_signed_metres_including_fall(self):
        control = Lane("biped", seed_id=86201)
        runner = dx.Displacement(Lane("biped", seed_id=86201))
        self.addCleanup(control.close)
        self.addCleanup(runner.close)
        for velocity in (-1., 1.):
            a, _ = control.reset()
            b, _ = runner.reset()
            np.testing.assert_array_equal(a, b)
            control.data.qvel[0] = runner.env.data.qvel[0] = velocity
            total = 0.
            for i in range(2500):
                action = np.zeros(6)
                x = control.data.qpos[0]
                a, _, *stop = control.step(action)
                b, r, *actual = runner.step(action)
                self.assertEqual(stop, actual)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(r, control.data.qpos[0] - x)
                if i == 0:
                    self.assertGreater(r * velocity, 0)
                total += r
                if stop[0]:
                    break
            self.assertTrue(control.fallen)
            self.assertAlmostEqual(total, control.x, places=12)

    @patch("tier1.train.check_space")
    def test_exact_restart_and_corrupt_block(self, _space):
        with tempfile.TemporaryDirectory() as tmp:
            full, split = Path(tmp)/"full", Path(tmp)/"split"
            dx.advance(full, 86201, 0, 10, 5)
            dx.advance(split, 86201, 0, 5, 5)
            dx.score(dx.block(split, 5)/"policy.pt", split/"scores.json", 86201, 5, "dx")
            dx.advance(split, 86201, 5, 10, 5)
            a, b = [torch.load(dx.block(p, 10)/"resume.pt", weights_only=True)
                    for p in (full, split)]
            for state in (a, b):
                for field in ("elapsed_s", "optimizer_s"):
                    del state["totals"][field]
                self.assertEqual(state["origin"]["setup"]["gamma"], 1.)
                self.assertEqual(state["totals"]["used"], [30000, 0, 0, 0])
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                if key in ("optimizer", "policy", "torch_rng", "numpy_rng"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                else:
                    self.assertEqual(a[key], b[key])
            (dx.block(split, 10)/"resume.pt").write_bytes(b"bad")
            with self.assertRaises(AssertionError):
                dx.advance(split, 86201, 10, 15, 5)


class ReportTests(unittest.TestCase):
    def test_extra_seeds_cannot_replace_pairs_or_mask_insufficient_pace_data(self):
        from earth_dx.report import paired_summary
        values = dict(dx=(7., 24), T1=(5., 20), joint=[.1]*20)
        rows = [(3000, s, values) for s in (86201, 86202, 86204, 86205)]
        self.assertEqual(paired_summary(rows), [])
        rows.append((3000, 86203, dict(values, joint=[.1]*19)))
        self.assertEqual(paired_summary(rows),
                         ["| 9,000,000 | 7.00 | 5.00 | +2.00 | 3/3 | 72/72 | 60/72 | — |"])
        rows[-1] = (3000, 86203, dict(values, joint=[.4]*24))
        self.assertTrue(paired_summary(rows)[0].endswith("| +0.200 |"))

    def test_mismatched_start_rejected(self):
        from earth_dx.report import collect
        keys = list(dx.KEYS)
        spec = dict(study="earth-dx-v1", seed=86201, measures=[150], keys=keys)
        races = [dict(key=k, start=str(k), event="earth", applied=[30, 0, 0, 0],
                      commands=30, survive=0, metres=1.) for k in keys]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, controls = root/"86201", root/"controls"/"86201"
            p = dx.block(folder, 150)
            dx.save(folder/"origin.json", spec)
            dx.save(p/"complete.json", dict(epoch=150, totals=dict(poses="same"),
                                            files={"policy.pt": "new"}))
            dx.save(controls/"manifest.json", dict(new_origin=spec,
                    ages={"150": dict(actor="old", poses="same")}))
            for arm, digest, target in [("dx", "new", p/"earth.json"),
                                        ("T1", "old", controls/"early.json")]:
                dx.save(target, dict(races=races, identity=dict(protocol=spec, arm=arm,
                        age=150, seed=86201, actor=digest)))
            self.assertEqual(len(collect(root)[0]), 1)
            data = dx.read(controls/"early.json")
            data["races"][0]["start"] = "wrong"
            dx.save(controls/"early.json", data, replace=True)
            with self.assertRaises(AssertionError):
                collect(root)
