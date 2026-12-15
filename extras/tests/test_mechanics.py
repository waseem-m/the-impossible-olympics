"""Cross-implementation, force, observation and scoring checks for the extra events."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import mujoco as mj
import numpy as np
from actors import actor
from meet import create,Heat
from walk import Walk
from pilots import reset_key
from running import Run,course,worlds,LEVELS
from impact import compare
from measure import judge,interval,spec,trial
from practice import environment,origin,OUT
from probe import paired


class Simulation(unittest.TestCase):
    def test_flight_peak_precedes_dip(self):
        from geometry import verify_flight
        gap=np.array([0.,.02,.12,.23,.30,.19,.014,.38,.44,.19,-.01])
        row=dict(off=1,cross=3,land=10,gap=.30,flight=.08)
        verify_flight(gap,.02,row)
        for wrong in (dict(gap=.44),dict(flight=.16),dict(cross=7),dict(off=2)):
            with self.assertRaises(AssertionError):
                verify_flight(gap,.02,{**row,**wrong})

    def test_original_hurdles(self):
        for key in (81001,90101):
            cold=Heat(create("Hurdles",key,seconds=20))
            cold.run_to(20)
            for name,l in zip(("Blitz","Atlas","Jolt"),cold.lanes):
                e=Run(dict(task="cat",parent=True))
                ob,_=e.reset(options={"key":key})
                f=actor(origin(name))
                for i in range(400):
                    ob,_,stop,cut,_=e.step(f(ob))
                    self.assertEqual(stop,i==399)
                    self.assertFalse(cut)
                np.testing.assert_array_equal(l.d.qpos,e.data.qpos)
                np.testing.assert_array_equal(l.d.qvel,e.data.qvel)
                self.assertEqual((l.hits,l.passed,l.clear),(e.hits,e.passed,e.clean))
            cold.close()

    def test_walker_original_every_decision(self):
        w=Walk(True)
        r=Run(dict(task="physics",parent=True))
        o,_=r.reset(options=dict(key=81001,event="earth"))
        old,_=w.reset(seed=reset_key("walker2d",81001))
        f=actor(origin("Walker"))
        for i in range(2500):
            np.testing.assert_array_equal(o,old)
            u=f(o)
            o,a,end,_,_=r.step(u)
            old,b,done,_,_=w.step(u)
            self.assertAlmostEqual(a,b,places=9)
            self.assertEqual(done,end)
        self.assertTrue(end and not r.fallen and r.x==w.x)

    def test_real_boxes(self):
        for key in range(90101,90111):
            for seconds in (20,40,60,80,100):
                a=course(key,seconds,"low")
                b=course(key,seconds,"high")
                self.assertEqual([x for x,h in a],[x for x,h in b])
                self.assertEqual(len(b),7*(seconds//20))
                self.assertTrue(all(.30<=h<=.42 for _,h in b))
        for task in ("cat","walk"):
            e=Run(dict(task=task,high=True))
            e.reset(options={"key":81001})
            for gid,i in e.gates.items():
                g=e.model.geom(gid)
                self.assertTrue(g.contype and g.conaffinity)
                x,h=e.bars[i]
                self.assertEqual(g.type,mj.mjtGeom.mjGEOM_BOX)
                self.assertAlmostEqual(g.pos[0]-e.x0,x)
                self.assertAlmostEqual(g.pos[2]+g.size[2],h)
                self.assertAlmostEqual(g.pos[2]-g.size[2],0.)
                self.assertAlmostEqual(g.size[0]*2,.11)

    def test_collision_is_physical(self):
        for task,name in (("cat","Jolt"),("walk","Walker")):
            for high in (False,True):
                cfg=dict(task=task,parent=True,high=high)
                row=compare(task,81001,origin(name),cfg)
                self.assertEqual(row["max_pre_dx"],0.)
                self.assertEqual(row["velocity_change_tick"],row["contact_tick"])
                self.assertGreater(abs(row["dx_100ms_m"]),.01)
                self.assertGreater(row["peak_sampled_normal_N"],0.)
                self.assertEqual(row["height_cm"],38 if high else 11)

    def test_physics_and_restoration(self):
        r=Run(dict(task="physics",enrich=True))
        r.reset(options=dict(key=81001,event="earth"))
        self.assertEqual(worlds("mix",2500),((0,0),(625,1),(1250,2),(1875,0)))
        self.assertEqual(worlds("leg",2500),((0,0),(625,3),(1500,0)))
        u=np.array([.15,-.6,.8,-.4,.5,1],dtype=np.float32)
        for w in (1,2,3,0):
            state=r.data.qpos.copy()
            r.world(w)
            np.testing.assert_array_equal(r.data.qpos,state)
            self.assertAlmostEqual(r.model.opt.gravity[2],-9.81*(.25 if w==1 else 1))
            np.testing.assert_allclose(r.model.geom_friction[:,0],r.coeff*(.05 if w==2 else 1))
            if w:
                self.assertAlmostEqual(r.obs()[17+w],LEVELS[w]-1.)
            r.step(u)
            np.testing.assert_allclose(r.data.ctrl[:3],u[:3])
            np.testing.assert_allclose(r.data.ctrl[3:],u[3:]*(.35 if w==3 else 1))
        np.testing.assert_array_equal(r.obs()[18:],np.zeros(57))

    def test_sensor_control(self):
        for task,name in (("cat","Jolt"),("walk","Walker")):
            _,paired_effect=paired(("flat",task,name,81001,None,True))
            self.assertEqual(paired_effect["marker_gap_difference"],0.)
            self.assertEqual(paired_effect["control_response"],0)
            e=Run(dict(task=task,enrich=True,high=True))
            obs,_=e.reset(options={"key":81001})
            self.assertFalse(obs[e.original:].any())
            e.data.qpos[0]=e.x0+10
            a=e.obs()
            e.cue=.12
            b=e.obs()
            np.testing.assert_array_equal(a[:e.original+14],b[:e.original+14])
            self.assertFalse(np.array_equal(a,b))
            e.cfg["range_only"]=True
            c=e.obs()
            e.cue=.4
            np.testing.assert_array_equal(e.obs(),c)

    def test_swimmer_common_metric(self):
        for name,variant in (("COM",False),("Root",True)):
            h=Heat(create("Swimmer",81001,variant,20))
            h.run_to(20)
            row,_=trial(*spec("pool",name),81001,"pool")
            self.assertEqual(row["metres"],h.lanes[2].e.com)
            if variant:
                self.assertEqual(row["root"],h.lanes[2].x)
                self.assertNotEqual(row["metres"],row["root"])
            h.close()


class JumpScore(unittest.TestCase):
    def test_examples(self):
        r=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.01)),
                          x0=0.,contacts=[],passages=[(0,56)],bars=[(5.,.4)],cat=True,impacts={})
        q=np.zeros((101,9))
        q[:,0]=np.arange(101)*.1
        z=np.zeros(101)
        z[40:61]=.5
        score=lambda:judge(r,q,z,z+.6,z==0,[])[0]
        self.assertEqual(score()["jump"],1)
        r.cat=False
        r.fallen=True
        self.assertEqual(judge(r,q[:82],z[:82],z[:82]+.6,z[:82]==0,[])[0]["jump"],0)
        r.fallen=False
        self.assertEqual(judge(r,q[:82],z[:82],z[:82]+.6,z[:82]==0,[])[0]["jump"],1)
        r.cat=True
        r.contacts=[(0,42)]
        self.assertEqual(score()["jump"],0)
        r.contacts=[]
        q[75,2]=1.7
        self.assertEqual(score()["jump"],0)
        q[:,2]=0.
        z[50]=0
        self.assertEqual((score()["clean"],score()["jump"]),(1,0))
        z[:]=0
        z[48:53]=.4
        self.assertEqual(score()["jump"],0)
        z[40:61]=.7
        r.passages=[]
        self.assertEqual(score()["jump"],0)
        self.assertIsNone(interval(z>0,-1))
        self.assertEqual(interval(z>0,50),(40,60))


if __name__=="__main__":
    unittest.main()
