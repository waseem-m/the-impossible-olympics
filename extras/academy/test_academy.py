import unittest
import numpy as np
import mujoco as mj

from academy.environment import Lesson, layout, LESSONS, X, OUT, DT
from academy.exam import geometry, vertical, final_rest, trial, RADII
from academy.projection import Students
from academy.train import Practice, SPAN
from measure import sample_bars, judge


class Body(unittest.TestCase):
    def test_geometry(self):
        e = Lesson()
        e.begin("race",1)
        self.assertEqual(e.model.opt.timestep*4,DT)
        self.assertEqual(e.model.opt.integrator,mj.mjtIntegrator.mjINT_RK4)
        np.testing.assert_allclose(e.radii,RADII)
        q = np.random.default_rng(213).normal(size=(100,9))
        axes,gap,feet,edge = geometry(q)
        real,_,floor,_ = sample_bars(e,q)
        np.testing.assert_allclose(gap,real,atol=2e-14)
        np.testing.assert_array_equal(floor,feet.any(axis=1))
        d = e.view
        for x,a,last in zip(q,axes,edge,strict=True):
            d.qpos[:] = x
            mj.mj_fwdPosition(e.model,d)
            for k,i in enumerate(e.ids):
                v = d.geom_xmat[i].reshape(3,3)[:,2]*e.halves[k]
                xy = (d.geom_xpos[i]+np.outer([-1,1],v))[:,[0,2]]
                self.assertLess(min(abs(xy-a[k]).max(),abs(xy[::-1]-a[k]).max()),2e-14)
            trailing = d.geom_xpos[e.ids,0]-abs(d.geom_xmat[e.ids,2])*e.halves-e.radii
            self.assertAlmostEqual(last,trailing.min())

    def test_sensor(self):
        e = Lesson()
        for task in ("run","stride","low","medium","race"):
            a = e.begin(task,19)
            if task=="run":
                ref = a
            np.testing.assert_array_equal(a,ref)
            self.assertFalse(a[18:].any())
        e.data.qpos[0] = 2.6
        self.assertEqual(e.obs()[22],1)
        self.assertAlmostEqual(e.obs()[24],3*e.bars[0][1])
        self.assertAlmostEqual(e.obs()[25:39].sum(),1)
        self.assertAlmostEqual(e.obs()[39:51].sum(),1)
        e.begin("race",19,reading=.15)
        e.data.qpos[0] = 2.6
        self.assertAlmostEqual(e.obs()[24],.45)
        self.assertNotEqual(e.bars[0][1],.15)

    def test_course(self):
        self.assertEqual(len(set(layout("race",i) for i in range(6))),6)
        e = Lesson()
        e.begin("race",29)
        self.assertEqual(e.gates,{1:0,2:1,3:2})
        for i,(x,h) in enumerate(e.bars):
            g = e.model.geom(f"gate{i}")
            np.testing.assert_allclose(g.pos,[x,0,h/2])
            np.testing.assert_allclose(g.size,[.055,.35,h/2])
        e.data.qpos[0] = X[0]
        mj.mj_forward(e.model,e.data)
        self.assertTrue(any(1 in c.geom for c in e.data.contact))
        e.advance(np.zeros(6))
        self.assertIn(0,e.hits)
        e.begin("stride",29)
        self.assertFalse(e.gates)

    def test_push(self):
        a, b = Lesson(), Lesson()
        np.testing.assert_array_equal(a.begin("stand",405),b.begin("recover",405))
        b.push_t = 1
        u = np.zeros(6)
        a.step(u)
        b.step(u)
        np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
        for t in range(1,12):
            a.step(u)
            b.step(u)
            self.assertEqual(b.data.xfrc_applied[1,0], b.force if t<=10 else 0.)
        self.assertGreater(np.linalg.norm(b.data.qvel-a.data.qvel),.01)
        b.begin("stand",405)
        self.assertFalse(b.data.xfrc_applied.any())

    def test_recording_does_not_change_motion(self):
        a,b = Lesson(),Lesson(record=True)
        for task in LESSONS:
            np.testing.assert_array_equal(a.begin(task,7331),b.begin(task,7331))
            rng = np.random.default_rng(8)
            while not a.stop:
                u = rng.normal(0,.18,6).clip(-1,1)
                x,y = a.step(u),b.step(u)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[1:],y[1:])
            np.testing.assert_array_equal(a.data.qpos,b.trace[b.stop])

    def test_landing(self):
        q = np.zeros((1501,9))
        q[:,1] = 1.22
        q[420:535,1] = 1.45
        gap = np.zeros(1501)
        gap[420:535] = .23
        floor = gap==0
        self.assertTrue(final_rest(q))
        self.assertEqual(vertical(q,gap,floor)[0],1)
        self.assertEqual(vertical(q,gap,np.zeros_like(floor))[0],0)
        self.assertEqual(vertical(q[:555],gap[:555],floor[:555])[0],0)
        q[-1,2] = 1.01
        self.assertFalse(final_rest(q))
        q[420:535,1] = 1.22
        self.assertEqual(vertical(q,gap,floor)[0],0)

    def test_cut(self):
        e = Practice(["stand","up"],42,0,1)
        e.reset()
        e.counter = SPAN-1
        _,_,end,cut,_ = e.step(np.zeros(6))
        self.assertTrue(cut)
        self.assertFalse(end)
        e.reset()
        self.assertEqual(e.skill,"up")
        self.assertEqual(e.episodes,{"stand":1,"up":1})
        e.data.qpos[1] = .75
        _,_,end,cut,_ = e.step(np.zeros(6))
        self.assertTrue(end)
        self.assertFalse(cut)

    def test_policy_handoff(self):
        from actors import actor

        # Exercise the same handoff in a clean checkout without a training archive.
        students = self.enterContext(Students())
        graduate, _ = students.source("academy", 128)
        cases = [(graduate, range(330000, 330006))]
        pilot = OUT / "solo/race-3101/8.pt"
        if pilot.exists():
            cases.append((pilot, range(320000, 320006)))
        for path, keys in cases:
            policy = actor(path)
            for key in keys:
                with self.subTest(checkpoint=path.name, key=key):
                    r, bars, e = trial(path, "race", key)
                    # The trainer checks falls at an 8 ms action boundary. The exam
                    # cuts that same integration at the first invalid 2 ms pose.
                    raw = e.trace[:e.stop + 1]
                    invalid = np.flatnonzero(
                        (raw[:, 1] <= 0.8) | (raw[:, 1] >= 2) | (np.abs(raw[:, 2]) >= 1)
                    )
                    self.assertEqual(r["stop"], invalid[0] if invalid.size else e.stop)
                    poses = raw[:r["stop"] + 1]
                    other = judge(e, poses, *sample_bars(e, poses))
                    self.assertEqual([x["jump"] for x in bars], [x["jump"] for x in other])
                    lane = Lesson()
                    obs = lane.begin("race", key)
                    while not lane.stop:
                        obs = lane.step(policy(obs))[0]
                        np.testing.assert_array_equal(lane.data.qpos, raw[lane.stop or lane.t * 4])
                    self.assertEqual(lane.stop, e.stop)
