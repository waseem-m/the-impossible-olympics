import unittest
import numpy as np

from arena_live.capture import (capture,roster,runners,places,Stadium,CAT,POOL,
                                LEVELS,description)
from arena_live.package import unpack,project
from extra_meet import Lane,Ticket
from running import Run
from actors import actor
from extra_meet import CLASSROOM


class Contest(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(len(roster()),18)
        self.assertEqual(runners("pool"),POOL)
        self.assertFalse(set(CAT)&set(runners("leg")))
        self.assertNotEqual(description("Stride I")["sha"],description("Stride")["sha"])
        for args in [("leg","Atlas",3),("earth","Point",3),("pool","Stride",3),
                     ("test","Jolt",3),("ice","Stride",-1)]:
            with self.assertRaises(ValueError):
                capture(args)

    def test_ruling(self):
        a = dict(game="earth",name="Atlas",metres=3.1416,valid=True,key=1)
        b = dict(a,name="Jolt",metres=3.1423)
        c = dict(a,name="Stride",metres=80,valid=False)
        self.assertEqual(places([a,b,c]),["Atlas","Jolt"])
        self.assertEqual(places([c]),[])
        self.assertEqual(places([dict(a,metres=3.14),b,c]),["Jolt"])
        with self.assertRaises(ValueError):
            places([a,dict(b,key=2)])

    def test_sensors_and_course(self):
        for name in ("Atlas","Vault","Leap","Switch"):
            e = Stadium(name,"moon")
            z = e.start(381002)
            self.assertFalse(e.bars)
            self.assertEqual(e.model.ngeom,len(e.ids)+1)
            if e.cat:
                self.assertTrue(np.array_equal(z[17:20],np.zeros(3)))
                e.world(1)
                np.testing.assert_array_equal(e.obs()[17:20],[-.75,0.,0.])
            with self.assertRaises(RuntimeError):
                e.start(381002)
            h = Stadium(name,"hurdles")
            h.start(381002)
            self.assertEqual(len(h.gates),7)
            for i,(x,y) in enumerate(h.bars):
                np.testing.assert_allclose(h.model.geom(f"gate{i}").pos,[h.x0+x,0.,y/2])

    def test_independent_plan(self):
        # Compare to the existing Live path for events it already supports.
        for name,game,original in [("Relay","leg","leg"),("Vault","hurdles","cat"),
                                   ("Leap","hurdles","walk"),("Surge","pool","pool")]:
            k = 381003
            src = Lane(Ticket(original,k),roster()[name],0)
            while not src.done:
                src.sample(getattr(src.e,"w",0))
            replay = capture((game,name,k))
            np.testing.assert_array_equal(np.stack(src.q),replay.q)
            self.assertAlmostEqual(src.info["metres"],replay.distance[-1],10)
            if replay.bars:
                self.assertEqual(src.info["jumps"],replay.outcome["jumps"])
                self.assertEqual(src.info["all_jumps"],int(replay.valid))
            packet = project(replay)
            x,p = unpack(packet)
            self.assertLess(packet["error_um"],500)
            self.assertEqual(len(x),len(p))
            self.assertAlmostEqual(x[-1],replay.distance[-1],3)

    def test_alternate_flat(self):
        # Flat body dynamics from an independently reset native MuJoCo model.
        import mujoco as mj
        e = Stadium("Jolt","mix")
        z = e.start(381005)
        spec = roster()["Jolt"]
        policy = actor(CLASSROOM/spec["file"])
        raw = Run(dict(task="cat",parent=True))
        raw.key = 381005
        raw.bars = ()
        raw._load(e.x0)
        raw.data.qpos[:],raw.data.qvel[:] = e.data.qpos,e.data.qvel
        mj.mj_forward(raw.model,raw.data)
        for t in range(400):
            w = (0,1,2,0)[t//100]
            self.assertEqual(e.w,w)
            q,v = raw.data.qpos,raw.data.qvel
            v = v.astype(np.float32)
            v[:2]/=10
            v[2:]/=20
            expected = np.r_[q[1:],v,np.eye(4)[w,1:]*(LEVELS[w]-1.),1.-t/400].astype(np.float32)
            np.testing.assert_array_equal(z,expected)
            raw.model.opt.gravity[2] = raw.gravity*(.25 if w==1 else 1.)
            raw.model.geom_friction[:,0] = raw.coeff*(.05 if w==2 else 1.)
            raw.data.ctrl[:] = policy(expected)
            mj.mj_step(raw.model,raw.data,nstep=5)
            z,_,_,_,_ = e.step(policy(z))
            np.testing.assert_array_equal(raw.data.qpos,e.data.qpos)


if __name__=="__main__":
    unittest.main()
