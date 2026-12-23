import unittest
import numpy as np
from . import course as c, learner as l, rotation as r


class RotatingChecks(unittest.TestCase):
    def test_exposure_and_continuity(self):
        tape = r.draw(9502, 23050)
        self.assertTrue((tape == r.draw(9502, 23050)).all())
        self.assertFalse((tape == r.draw(9501, 23050)).all())
        for lane in range(8):
            w = tape[:, lane]
            changed = np.flatnonzero(np.diff(w))
            self.assertTrue(((w[changed] == 0) != (w[changed + 1] == 0)).all())

    def test_actual_laws_and_blind_history(self):
        school = r.Rotating(9503, 3)
        trainer = l.setup(9503)
        same = c.environment()
        for j, e in enumerate(school.races):
            key, _ = l.scenario(9503, j, 0)
            same.reset(options={"key": key, "event": "earth"})
            self.assertTrue(np.array_equal(e.data.qpos, same.data.qpos))
            self.assertTrue(np.array_equal(e.data.qvel, same.data.qvel))
            np.testing.assert_array_equal(school.history.b[j], c.body(same.obs()))
            self.assertEqual(e.w, school.tape[0, j])
            self.assertFalse(school.history.frames[j].any())
        for i in range(2):
            batch = school.collect(*trainer[:2])
            self.assertTrue((np.bincount(batch[5].numpy()) == l.SIZE//4).all())
            ends = batch[-1].numpy().astype(bool)
            next_frames = batch[1].numpy()[8:][ends[:-8]]
            self.assertFalse(next_frames.any())
        self.assertGreater(school.fall, 0)
        self.assertGreater(school.onsets.sum(), 0)
        same.close()
        school.close()

    def test_native_motion(self):
        school = r.Rotating(9502, 2)
        # Independent forward dynamics: apply requested command to a clean
        # Walker with the same qpos, qvel and law at each boundary.
        for j, e in enumerate(school.races):
            key, _ = l.scenario(9502, j, 0)
            model = c.mujoco.MjModel.from_xml_path(str(c.rn.WALK_XML))
            d = c.mujoco.MjData(model)
            d.qpos[:], d.qvel[:] = e.data.qpos, e.data.qvel
            w = school.tape[0, j]
            if w == 1:
                model.opt.gravity[2] *= .25
            if w == 2:
                model.geom_friction[:, 0] *= .05
            c.mujoco.mj_forward(model, d)
            rng = np.random.default_rng([key, 9811])
            for _ in range(20):
                u = rng.uniform(-.15, .15, 6).astype(np.float32)
                d.ctrl[:] = u
                if w == 3:
                    d.ctrl[3:] *= .35
                for _ in range(4):
                    c.mujoco.mj_step(model, d)
                _, _, done, _, _ = e.step(u)
                np.testing.assert_array_equal(e.data.qpos, d.qpos)
                np.testing.assert_array_equal(e.data.qvel, d.qvel)
                if done:
                    break
        school.close()
