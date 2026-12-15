"""Numerical and end-user safeguards for the added events."""
from pathlib import Path
import json
import unittest

import numpy as np
from running import Run,worlds,changes
from practice import command,origin,environment,training_env,ROOT,OUT
from measure import spec,trial
from extra_meet import Ticket,crew,Lane,Race,entrant,replay
from geometry import distance
from probe import take,CONDITIONS

from tests.evidence import recorded, DATA


class Geometry(unittest.TestCase):
    def test_segments(self):
        # Box centre 3, depth .11, height .40. All radii .04.
        z=np.array([[[2.7,.5],[3.3,.5]],    # horizontal, above
                    [[3.,-.2],[3.,.9]],     # through, neither endpoint inside
                    [[2.7,.2],[3.6,.2]],    # horizontal through
                    [[3.085,.44],[3.2,.44]], # top right corner, .03/.04 offsets
                    [[3.095,.2],[3.4,.2]],  # exact tangent
                    [[2.,0.],[2.,0.]],      # single point
                    [[3.150,.375],[3.05,.475]]]) # diagonal, projection of corner
        ds=distance(z,np.full(len(z),.04),3.,.4)
        np.testing.assert_allclose(ds,[.06,-.04,-.04,.01,0.,.905,.07/np.sqrt(2)-.04],atol=1e-11)
        np.testing.assert_allclose(ds,distance(z[:,::-1],np.full(len(z),.04),3.,.4),atol=1e-11)

    def test_geometry_rejects_skim(self):
        z=np.array([[[[0.,.4399],[1.,.4399]]],[[[0.,.441],[1.,.441]]]])
        self.assertLess(distance(z,np.array([.04]),.5,.4)[0,0],0.)
        self.assertGreater(distance(z,np.array([.04]),.5,.4)[1,0],0.)

    def test_class_course_replay(self):
        pattern=(12,26,40,12,40,26,40)
        for kind in ("cat","walk"):
            for layout in [(5,),[8]*6+[56],[.3]*7,["30"]*7,[True]*7]:
                with self.assertRaises(ValueError):
                    Ticket(kind,layout=layout)
            t=Ticket(kind,layout=pattern,seconds=40)
            env=Run(dict(task=kind,high=True),40)
            original,_=env.reset(options=Ticket(kind,seconds=40).options(0))
            x=[p for p,_ in env.bars]
            changed,_=env.reset(options=t.options(0))
            np.testing.assert_array_equal(original,changed)
            self.assertEqual([p for p,_ in env.bars],x)
            self.assertEqual(tuple(round(100*h) for _,h in env.bars),pattern*2)
            for j,(_,h) in enumerate(env.bars):
                g=env.model.geom(f"gate{j}")
                self.assertEqual(g.pos[2]+g.size[2],h)
                self.assertGreater(int(g.contype[0]),0)
            env.close()
        with self.assertRaises(ValueError):
            Ticket("pool",layout=pattern)
        raw=[entrant(name,"example","cat",name) for name in ("Blitz","Jolt","Atlas")]
        t=Ticket("cat",layout=pattern)
        r=Race(t,raw)
        r.advance(20.)
        document=json.loads(json.dumps(r.record()))
        again=replay(document,raw)
        self.assertEqual(again.ticket,t)
        self.assertEqual(again.record(),r.record())
        again.close()
        r.close()

    @recorded
    def test_shifted_bar_and_same_trajectory_on_replay(self):
        for d in (7.,12.5,float("nan"),8.4,True,"10"):
            self.assertRaises(ValueError,Ticket,"cat",first_x=d)
        self.assertRaises(ValueError,Ticket,"earth",first_x=8.)
        t=Ticket("cat",first_x=11.5,lab=1,bar=3)
        raw=[entrant("First","practice","cat","adaptive1/jump/1280") for _ in range(3)]
        r=Race(t,raw)
        for i,l in enumerate(r.lanes):
            self.assertEqual(l.mask[0][0],11.5)
            self.assertEqual(l.mask[2][1],(.12,.26,.4)[i])
        r.advance(20.)
        log=json.loads(json.dumps(r.record()))
        self.assertEqual(log["ticket"]["first_x"],11.5)
        again=replay(log,raw)
        self.assertEqual(again.ticket,t)
        again.close()
        r.close()

    def test_same_pre_cue(self):
        e=Run(dict(task="walk",feel=True,enrich=True,high=True))
        a,_=e.reset(options=dict(key=90103,first=.12))
        q=e.data.qpos.copy()
        b,_=e.reset(options=dict(key=90103,first=.40))
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(q,e.data.qpos)
        e.data.qpos[0]=e.x0+e.bars[0][0]-3.61
        self.assertFalse(e.obs()[18:].any())
        e.data.qpos[0]+=.02
        o=e.obs()
        self.assertTrue(o[18:].any())
        self.assertAlmostEqual(o[32],1.)
        e.cue=.12
        self.assertAlmostEqual(e.obs()[32],.30)
        e.cfg["range_only"]=True
        u=e.obs()
        e.cue=.40
        np.testing.assert_array_equal(e.obs(),u)
        self.assertAlmostEqual(u[32],.65)
        e.close()


class Controls(unittest.TestCase):
    def test_public_warning_and_mask(self):
        e=Run(dict(task="physics",alert=True))
        o,_=e.reset(options=dict(key=81001,event="moon"))
        self.assertFalse(o[18:].any())
        e.t=374
        self.assertFalse(e.obs()[18:].any())
        e.t=375
        self.assertEqual(e.obs()[-7],1.)
        e.t=500
        self.assertEqual(e.obs()[-3],.5)
        e.t=625
        e.world(1)
        self.assertFalse(e.obs()[-8:].any())
        e.t=1375
        self.assertAlmostEqual(e.obs()[18],-.75)
        self.assertEqual(e.obs()[-8],1.)
        e.cfg["disabled_warning"]=True
        self.assertFalse(e.obs()[-8:].any())
        self.assertAlmostEqual(e.obs()[18],-.75)

    def test_training_schedule(self):
        for world in ("moon","ice","leg","mix","earth","varied"):
            for k in range(80):
                plan=changes(dict(course=world,scheduled=.5),10000000+k,2500)
                self.assertEqual(plan[0],(0,0))
                self.assertEqual(plan[-1][1],0)
                self.assertTrue(all(0<=t<2500 for t,w in plan))
                self.assertEqual([t for t,w in plan],sorted(set(t for t,w in plan)))
                if world in ("moon","ice","leg"):
                    self.assertEqual(plan[2][0]-plan[1][0],875)

    def test_action_spaces(self):
        for link in (None,0.,.4):
            cfg=dict(task="walk",link=link,hold=2,high=True)
            e=training_env(cfg)
            e.reset(seed=11850)
            base=e.unwrapped
            a=np.array([.25,-.9,.86,.6,-.9,.9],np.float32)[:e.action_space.shape[0]]
            e.step(a)
            self.assertEqual(base.t,2)
            expected=(np.tile(a,2) if link==0 else
                      np.clip(np.r_[a[:3]+link*a[3:],a[:3]-link*a[3:]],-1,1) if link else a)
            np.testing.assert_array_equal(expected,base.data.ctrl)
            fn=command(lambda x:x,cfg)
            self.assertEqual([fn(i) for i in range(6)],[0,0,2,2,4,4])
            e.close()

    def test_ticket(self):
        for cm in (5,26,32,55):
            t=Ticket("walk",middle_cm=cm,lab=3)
            readings=[t.options(i) for i in range(3)]
            self.assertEqual([z["first"] for z in readings],[.4]*3)
            self.assertEqual([z["cue"] for z in readings],[.12,cm/100,.4])
        for opts in (dict(middle_cm=56),dict(lab=4),dict(middle_cm=4),dict(event="pool",lab=1)):
            with self.assertRaises(ValueError):
                Ticket(**opts)
        t=Ticket("cat",lab=1)
        info=dict(events={"cat":["a","b","c"]},runners={"d":1},lab={"cat":"d"})
        self.assertEqual(crew(t,info),[1]*3)
        self.assertEqual(Ticket("walk",lab=2).options(2)["cue"],.12)

    def test_later_bar(self):
        t=Ticket("cat",lab=2,bar=3,height="varied")
        first,last=Run(dict(task="cat",high=True)),Run(dict(task="cat",high=True))
        a,_=first.reset(options=t.options(0))
        b,_=last.reset(options=t.options(2))
        self.assertEqual(first.bars[2][1],.12)
        self.assertEqual(last.bars[2][1],.40)
        self.assertEqual(first.bars[:2]+first.bars[3:],last.bars[:2]+last.bars[3:])
        for i in (0,1,2,3):
            for runner in (first,last):
                runner.next=i
                runner.data.qpos[0]=runner.x0+first.bars[i][0]-2.3
            a,b=first.obs(),last.obs()
            if i==2:
                self.assertAlmostEqual(a[-1],1.)
                self.assertAlmostEqual(b[-1],.30)
            else:
                np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            Ticket("walk",lab=1,bar=8)

    def test_overrides_and_replay(self):
        rows=[entrant("Runner "+str(i),"trained on Earth","physics","Walker") for i in range(3)]
        race=Race(Ticket("leg"),rows)
        race.advance(.71)
        self.assertTrue(race.switch(1))
        race.advance(1.03)
        self.assertTrue(race.switch(-1))
        race.advance(20.)
        data=race.record()
        check=replay(data,rows)
        self.assertEqual(check.record(),data)
        self.assertEqual(data["changes"][:3],[[0,0],[89,1],[129,0]])
        self.assertTrue(check.manual_at(.8))
        self.assertFalse(check.manual_at(1.2))
        self.assertIsNone(check.warning_at(2.99))
        self.assertEqual(check.warning_at(3.),(3,2.))
        self.assertIsNone(check.warning_at(5.))
        self.assertEqual(check.warning_at(10.),(0,2.))
        self.assertIsNone(check.warning_at(12.))
        self.assertEqual(check.attempts(0),[])
        check.close()
        self.assertFalse(race.switch(0))
        with self.assertRaises(ValueError):
            race.advance(19.)
        race.close()

    @unittest.skipUnless((DATA/"adaptive1/jump/1280.pt").exists(),"optional archive")
    @recorded
    def test_adaptation_and_playback(self):
        name="adaptive1/jump/1280"
        rows=[entrant("Cat","height test","cat",name)]*3
        race=Race(Ticket("cat",lab=3),rows)
        race.advance(20.)
        clean_cmd=[]
        for i,l in enumerate(race.lanes):
            cfg=spec("cat",name)
            row,b=trial(*cfg,81001,"cat","high",override=l.ticket.options(i))
            self.assertEqual(row["digest"],l.info["digest"])
            self.assertEqual(b,l.detail)
        gap=race.lanes[0].mask[0][0]
        where=np.flatnonzero(np.asarray(race.lanes[0].q)[::5,0]-race.lanes[0].x0>gap-3.6)[0]
        np.testing.assert_array_equal(race.lanes[0].q[:5*where+1],race.lanes[2].q[:5*where+1])
        self.assertFalse(np.array_equal(race.lanes[0].actions[where],race.lanes[2].actions[where]))
        self.assertEqual([lane.detail[0]["jump"] for lane in race.lanes],[0,1,1])
        for i in range(3):
            b=race.lanes[i].detail[0]
            ix=min(v for v in (b["hit"],b["cross"]) if v>=0)
            self.assertEqual(race.attempts(i)[0],(ix*.01,1))
        race.close()

if __name__=="__main__":
    unittest.main()

