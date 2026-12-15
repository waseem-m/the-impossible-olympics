import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import mujoco as mj
from academy.environment import Lesson, EXAMS
from academy.projection import poses, winners, ruling, verify_classroom
from academy.replay import NAMES, WEEKS, render
from academy.timetable import plan
from meet import capsules


class Screening(unittest.TestCase):
    def test_readback_includes_shared_renderer(self):
        # Structural round-trip only. The full physics check uses the released actors.
        tags = [f"{a}/{u}/{t}" for a in NAMES for u in WEEKS for t in EXAMS]
        sample = dict(
            names=NAMES,
            weeks=WEEKS,
            seed=3301,
            start=333001,
            pilot=False,
            slots=384,
            tapes=dict.fromkeys(tags),
            orders={a: plan(a, 3301) for a in NAMES},
        )
        mock = SimpleNamespace(
            seed=3301, race_key=333001, scale=3, pilot=False, check_tape=lambda k: None
        )
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            p = Path(folder) / "test.html"
            render(p, sample)
            verify_classroom(p, mock)
            self.assertNotIn("ACADEMY_PAINTER", p.read_text())
            p.write_text(p.read_text().replace("function athlete(", "function changed("))
            with self.assertRaises(AssertionError):
                verify_classroom(p, mock)

    def test_directed_capsules(self):
        lane = Lesson(record=True)
        lane.begin("race", 333001)
        rng = np.random.default_rng(3301)
        q = rng.uniform(-0.95, 0.95, (100, 9))
        q[:, 1] += 1.2
        for joints, record in zip(q, poses(q), strict=True):
            lane.view.qpos[:] = joints
            mj.mj_fwdPosition(lane.model, lane.view)
            expected = capsules(lane.model, lane.view, lane.ids, [0, 2], [lane.x0, 0])
            np.testing.assert_allclose(record, expected, rtol=0.0, atol=3e-14)

    def test_placement(self):
        def runners(times):
            return [
                dict(arm=a, metrics=dict(finish=t, success=t is not None))
                for a, t in zip(("direct", "ramp", "academy"), times, strict=True)
            ]

        self.assertEqual(winners(runners((None, None, None))), ([], None))
        self.assertEqual(winners(runners((None, 5999, 6000))), (["Progressive"], 5999))
        self.assertEqual(winners(runners((3457, 3456, 3456))), (["Progressive", "Academy"], 3456))

    def test_live_call(self):
        gate = dict(jump=1, hit=-1, check=2100, passed=2000)
        self.assertIsNone(ruling(gate, 2000, 4000))
        self.assertEqual(ruling(gate, 2100, 4000), "clear")
        gate.update(passed=2422)
        self.assertIsNone(ruling(gate, 2421, 4000))
        gate.update(jump=0, hit=1850)
        self.assertIsNone(ruling(gate, 1849, 4000))
        self.assertEqual(ruling(gate, 1850, 4000), "hit")
        gate.update(hit=-1)
        self.assertEqual(ruling(gate, 4000, 4000), "miss")
