"""No RL updates in these tests. Cover the representation and training-only resets."""
from pathlib import Path
from tests.evidence import DATA
import tempfile
import unittest

import mujoco as mj
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from approach_states import put,state
from measure import spec,body_metrics
from practice import init,actor
from running import Run


def model(env):
    return ActorCriticPolicy(env.observation_space,env.action_space,lambda _:1.e-4,
                             net_arch=dict(pi=[64,64],vf=[64,64]))


class Inputs(unittest.TestCase):
    def test_insert_without_corrupting_feet(self):
        cfg=dict(task="walk",feel=True,high=True)
        old=Run(cfg)
        new=Run(dict(cfg,enrich=True))
        x=old.reset(options=dict(key=90105))[0]
        new.reset(options=dict(key=90105))
        a=model(old)
        b=model(new)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"source.pt"
            torch.save(a.state_dict(),path)
            init(b,dict(new.cfg,relocate_feet=True,init=str(path)))
        for name,m in a.state_dict().items():
            out=b.state_dict()[name]
            if out.shape!=m.shape:
                self.assertEqual(tuple(out.shape),(64,57))
                self.assertEqual(torch.count_nonzero(out[:,33:49]),0)
                out=torch.cat([out[:,:33],out[:,49:]],dim=1)
            torch.testing.assert_close(m,out,rtol=0,atol=0)
        for r in (old,new):
            r.data.qpos[0]+=r.bars[0][0]-1.3
        x=old.obs()
        y=new.obs()
        self.assertEqual(len(x),41)
        self.assertEqual(len(y),57)
        self.assertTrue(y[33:49].any() and y[-8:].any())
        np.testing.assert_array_equal(x,np.r_[y[:33],y[-8:]])
        with torch.no_grad():
            for p,q in zip(a(torch.tensor(x[None]),True),b(torch.tensor(y[None]),True)):
                torch.testing.assert_close(p,q,rtol=1.e-6,atol=1.e-6)

    def test_context_body_products(self):
        cfg=dict(task="physics",alert=True)
        original=Run(cfg)
        new=Run(dict(cfg,enrich=True))
        a,b=model(original),model(new)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"source.pt"
            torch.save(a.state_dict(),path)
            init(b,dict(new.cfg,relocate_warning=True,init=str(path)))
        for e in (original,new):
            e.reset(options=dict(key=90101,event="mix"))
        for world,step in ((0,0),(0,500),(1,1126),(2,1680),(3,1250)):
            for e in (original,new):
                e.t=step
                e.world(world)
            x,y=original.obs(),new.obs()
            np.testing.assert_array_equal(x,np.r_[y[:21],y[-8:]])
            for k in (1,2,3):
                start=21+18*(k-1)
                np.testing.assert_array_equal(y[start:start+18],x[:18]*int(k==world))
            with torch.no_grad():
                for p,q in zip(a(torch.tensor(x[None]),True),b(torch.tensor(y[None]),True)):
                    torch.testing.assert_close(p,q,rtol=1.e-6,atol=1.e-6)

    def test_neutral_basis_keeps_the_actual_sensor(self):
        env=Run(dict(task="walk",high=True,timing=True,height_reference=.4,height_basis=.26))
        for cue in (.12,.40):
            env.reset(options=dict(key=90101,height="high",first=.4,cue=cue))
            env.data.qpos[0]=env.bars[0][0]+env.x0-1.
            obs=env.obs()
            if cue==.12:
                saved=obs
                self.assertAlmostEqual(float(obs[-1]),.28/.30)
                env.cfg["range_only"]=True
                self.assertAlmostEqual(float(env.obs()[-1]),.14/.30)
                env.cfg["range_only"]=False
            else:
                np.testing.assert_array_equal(obs[:77],saved[:77])
                self.assertFalse(obs[77:].any())

    def test_support_measurements_and_pace(self):
        from walk import FootSensor
        cfg=dict(task="walk",high=True,timing=True,landing=True,momentum=True)
        a=Run(cfg)
        b=Run(dict(cfg,support=True,pace=6.,target_speed=3.4,bandwidth=1.2))
        ref=Run(dict(b.cfg,height_reference=.4,height_basis=.4))
        for e in (a,b,ref):
            e.reset(options=dict(key=90101,first=.4))
            e.data.qpos[0]+=e.bars[0][0]-2.1
            mj.mj_forward(e.model,e.data)
        f=FootSensor(a.model)
        contact=False
        for i in range(60):
            u=np.ones(6)*.03
            x,v,end,_,_=a.step(u)
            y,w,d,_,_=b.step(u)
            z,*_=ref.step(u)
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
            self.assertEqual(end,d)
            np.testing.assert_array_equal(x,y[:123])
            np.testing.assert_array_equal(y,z[:159])
            self.assertFalse(z[159:].any())
            ref.cue=.1
            np.testing.assert_allclose(ref.obs()[159:318],y,atol=1.e-6)
            ref.cue=.4
            _,r,l,_=f.read(a.data)
            np.testing.assert_allclose(y[[128,134]],[min(2.,r),min(2.,l)],atol=1.e-6)
            contact=contact or r+l>0
            mj.mj_subtreeVel(a.model,f.aux)
            speed=f.aux.subtree_linvel[1,0]
            self.assertAlmostEqual(w-v,6.*np.exp(-.5*((speed-3.4)/1.2)**2))
            for k,foot in enumerate(b.feet):
                jac=np.empty((3,a.model.nv))
                mj.mj_jacGeom(a.model,f.aux,jac,None,foot)
                vel=jac@f.aux.qvel
                np.testing.assert_allclose(y[125+6*k:127+6*k],vel[[0,2]]/4.,atol=1.e-6)
            if end:
                break
        self.assertTrue(contact)
        for e in (a,b,ref):
            e.close()

    def test_untouched_world_columns(self):
        from practice import world_inputs
        for world in ("moon","ice","leg"):
            cfg=dict(task="physics",only_worlds=[world],alert=True,enrich=True)
            live=list(world_inputs(cfg))
            self.assertEqual(len(live),21)
            env=Run(cfg)
            for ev in ("moon","ice","leg","mix","earth"):
                env.reset(options=dict(key=90101,event=ev))
                for t,w in env.plan:
                    if t:
                        env.t=t-1
                        env.world(0)
                        self.assertEqual(env.obs()[live].any(),w==("earth","moon","ice","leg").index(world))
                    env.t=t
                    env.world(w)
                    self.assertEqual(env.obs()[live].any(),w==("earth","moon","ice","leg").index(world))
            env.close()

    def test_cat_height_reference(self):
        plain=dict(task="cat",high=True,gain=1.6)
        base=Run(plain)
        e=Run(dict(plain,height_reference=.40,height_basis=.4))
        for r in (base,e):
            r.reset(options=dict(key=90103,height="high",first=.4))
            r.data.qpos[0]=r.bars[0][0]+r.x0-1.20
        assert e.reference_width==36
        a,b=base.obs(),e.obs()
        np.testing.assert_array_equal(a,b[:36])
        self.assertFalse(b[36:].any())
        e.cue=.1
        x=e.obs()
        np.testing.assert_array_equal(a,x[:36])
        np.testing.assert_allclose(a,x[36:72],atol=1.e-6)
        self.assertAlmostEqual(float(x[-1]),1.)
        e.cfg["range_only"]=True
        self.assertAlmostEqual(float(e.obs()[-1]),.14/.30)
        e.data.qpos[0]-=4.
        self.assertFalse(e.obs()[36:].any())

    def test_motion_product_layouts(self):
        base=dict(task="walk",timing=True,high=True)
        ordinary=Run(dict(base,momentum=True))
        old=Run(dict(base,momentum=True,height_reference=.4))
        new=Run(dict(base,momentum=True,landing=True,height_reference=.4,height_basis=.385))
        for env in (ordinary,old,new):
            env.reset(options=dict(key=90104,height="high",first=.1))
            env.data.qpos[0]=env.bars[0][0]+env.x0-1.1
        a,b,c=ordinary.obs(),old.obs(),new.obs()
        self.assertEqual((len(a),len(b),len(c)),(101,179,247))
        np.testing.assert_array_equal(a[:77],b[:77])
        np.testing.assert_allclose(b[:77],b[77:154])
        self.assertAlmostEqual(float(b[154]),1.)
        np.testing.assert_array_equal(a[77:],b[155:])
        np.testing.assert_allclose(c[:123],c[123:246])
        new.cue=.4
        np.testing.assert_array_equal(new.obs()[:123],c[:123])
        self.assertFalse(new.obs()[123:].any())

    def test_foot_proximity_and_phase(self):
        from running import foot_risk
        self.assertEqual(foot_risk(0.,.15,.10,.32,.2),1.)
        self.assertAlmostEqual(foot_risk(.255,.2,.10,.32,.2),.25)
        self.assertAlmostEqual(foot_risk(-.215,.4,.10,.32,.2),.25)
        self.assertEqual(foot_risk(-.25,.53,.10,.32,.2),0.)
        cfg=dict(task="walk",timing=True,high=True,wide=True,landing=True)
        a=Run(cfg)
        b=Run(dict(cfg,phase=True,proximity=12.,room=.18))
        for e in (a,b):
            e.reset(options=dict(key=90101,height="high",first=.32))
            e.data.qvel[0]=3.
        self.assertFalse(b.obs()[-170:].any())
        self.assertEqual(b.close_cost(0),0.)
        for e in (a,b):
            e.data.qpos[0]=e.x0+e.bars[0][0]-1.9
        x,y=a.obs(),b.obs()
        self.assertEqual(len(y),269)
        np.testing.assert_array_equal(x,y[:99])
        np.testing.assert_allclose(y[99:].reshape((10,17)).sum(axis=0),x[:17],atol=1.e-6)
        b.data.qpos[0]+=1.85
        before=state(b)
        fee=b.close_cost(0)
        self.assertGreater(fee,12.)
        self.assertLessEqual(fee,24.)
        np.testing.assert_array_equal(before,state(b))
        b.hits={0}
        self.assertEqual(b.close_cost(0),0.)

    def test_phased_jump_products(self):
        cfg=dict(task="walk",timing=True,wide=True,high=True,landing=True,phase=True)
        a=Run(cfg)
        b=Run(dict(cfg,height_reference=.4,height_basis=.4))
        for e in (a,b):
            e.reset(options=dict(key=90102,height="high",first=.4))
            self.assertFalse(e.obs()[99:].any())
        self.assertEqual(b.observation_space.shape,(539,))
        self.assertEqual((b.phase_start,b.reference_width),(99,269))
        for gap in (3.599,2.43,1.2,.04,-.55):
            for e in (a,b):
                e.data.qpos[0]=e.x0+e.bars[0][0]-gap
                e.data.qvel[:3]=[3.2,.8,.14]
            b.cue=.40
            x,y=a.obs(),b.obs()
            np.testing.assert_array_equal(x,y[:269])
            self.assertTrue(x[99:].any())
            self.assertFalse(y[269:].any())
            b.cue=.10
            z=b.obs()
            np.testing.assert_array_equal(x,z[:269])
            np.testing.assert_array_equal(x,z[269:538])
            self.assertEqual(z[-1],1.)
            b.cue=.25
            np.testing.assert_array_equal(b.obs()[269:],z[269:]*.5)
            b.cue=.43
            np.testing.assert_allclose(b.obs()[269:],z[269:]*(-.1),atol=1.e-7)

    def test_alert_and_current_body_products(self):
        for context in (False,True):
            base=dict(task="physics",alert=True,enrich=context)
            c=dict(base,balance_readings=True)
            a,b,d=Run(base),Run(c),Run(dict(c,spin_cost=.75))
            q=Run(dict(c,disabled_warning=True))
            for e in (a,b,d,q):
                e.reset(options=dict(key=91101,event="mix"))
            for t,k,w in [(0,0,-1),(375,0,1),(625,1,-1),(1100,1,2),(1250,2,-1),
                          (1874,2,0),(1875,0,-1),(2468,3,-1)]:
                for e in (a,b,d,q):
                    e.t=t
                    e.world(k)
                    e.data.qvel[2]=2.43
                old=a.obs()
                obs=b.obs()
                self.assertEqual(obs.size,old.size+64)
                np.testing.assert_array_equal(old,obs[:-64])
                block=obs[-64:].reshape(8,8)
                self.assertGreater(abs(block[0,4]),.01)
                np.testing.assert_array_equal(block[0],block[k])
                for i in (1,2,3):
                    if k!=i:
                        self.assertFalse(block[i].any())
                for i in range(4):
                    np.testing.assert_array_equal(block[4+i],block[0]*int(w==i))
                no=q.obs()
                np.testing.assert_array_equal(no[-64:-32],obs[-64:-32])
                self.assertFalse(no[-32:].any() or no[-72:-64].any())
            y,r,*_=b.step(np.zeros(6))
            z,v,*_=d.step(np.zeros(6))
            np.testing.assert_array_equal(b.data.qpos,d.data.qpos)
            np.testing.assert_array_equal(y,z)
            self.assertAlmostEqual(r-v,.75*min(4.,(5*float(z[-60])/4.)**2))

    def test_range_preview_omits_height_until_cue(self):
        for phase in (False,True):
            c=dict(task="walk",timing=True,high=True,wide=True,landing=True,phase=phase,
                   height_reference=.4,height_basis=.4)
            a,b=Run(c),Run(dict(c,range_preview=True))
            for e in (a,b):
                e.reset(options=dict(key=91106,height="high",first=.40))
            n=a.observation_space.shape[0]
            self.assertEqual(b.before_width,n)
            self.assertEqual(len(b.obs()),n+144)
            for gap in (6.41,6.39,5.25,3.61,3.59,.5,-.3):
                for e in (a,b):
                    e.data.qpos[0]=e.x0+e.bars[0][0]-gap
                    e.cue=.4
                x,y=a.obs(),b.obs()
                np.testing.assert_array_equal(x,y[:n])
                b.cue=.12
                z=b.obs()
                if gap>=3.6:
                    np.testing.assert_array_equal(z,y)
                else:
                    self.assertFalse(np.array_equal(z,y))
                if 3.6<gap<6.4:
                    t=y[n:].reshape(8,18)
                    self.assertAlmostEqual(t[:,17].sum(),1.,places=6)
                    self.assertAlmostEqual(3.6+.4*(t[:,17]@np.arange(8)),gap,places=5)
                    np.testing.assert_allclose(t[:,:17].sum(axis=0),x[:17],atol=1.e-6)
                else:
                    self.assertFalse(y[n:].any())

    def test_added_units_do_not_initially_change_the_actor(self):
        from tempfile import TemporaryDirectory
        c=dict(task="walk",high=True,wide=True,timing=True,landing=True,phase=True)
        a=Run(c)
        b=Run(dict(c,range_preview=True))
        old=model(a)
        wide=ActorCriticPolicy(b.observation_space,b.action_space,lambda _:1.e-4,
                              net_arch=dict(pi=[128,128],vf=[128,128]))
        with TemporaryDirectory() as d:
            f=Path(d)/"start.pt"
            torch.save(old.state_dict(),f)
            init(wide,dict(c,init=str(f),expand_hidden=True,width=128))
        x=torch.randn(40,b.observation_space.shape[0])
        x0=x[:,:a.observation_space.shape[0]]
        with torch.no_grad():
            u0=old.get_distribution(x0).distribution.mean
            u=wide.get_distribution(x).distribution.mean
            torch.testing.assert_close(u0,u,atol=1.e-6,rtol=1.e-5)
            torch.testing.assert_close(old.predict_values(x0),wide.predict_values(x),atol=2.e-6,rtol=1.e-5)
            self.assertAlmostEqual(wide.action_net.weight[:,64:].abs().sum().item(),0.)
            self.assertTrue(wide.mlp_extractor.policy_net[0].weight[64:,:269].abs().sum()>0)
            self.assertFalse(wide.mlp_extractor.policy_net[0].weight[:,269:].any())

    def test_only_first_gate_moves_in_the_position_diagnostic(self):
        for task in ("cat","walk"):
            a=Run(dict(task=task,high=True))
            opts=dict(key=91104,height="varied",first=.40)
            a.reset(options=opts)
            start,rest,x=a.data.qpos.copy(),a.bars[1:],a.x0
            for d in (8.,8.5,11.,12.):
                a.reset(options=dict(opts,first_x=d))
                self.assertEqual(a.bars,((d,.4),*rest))
                np.testing.assert_equal(start,a.data.qpos)
                self.assertAlmostEqual(a.model.geom("gate0").pos[0]-x,d)
                self.assertAlmostEqual(a.model.geom("gate0").size[2],.20)
            for d in (7.75,12.01,float("nan")):
                self.assertRaises(ValueError,a.reset,options=dict(opts,first_x=d))

    def test_order_uses_same_physics_and_seven_heights_per_key(self):
        from running import order_bars,course,HEIGHT_BANDS
        positions=[set() for _ in range(7)]
        for k in range(10000100,10000356):
            bars=course(k,20,"varied")
            rising,rr=order_bars(bars,k,"rise")
            shuffled,ss=order_bars(bars,k,"shuffle")
            self.assertEqual([x for x,_ in bars],[x for x,_ in shuffled])
            self.assertEqual([x for x,_ in bars],[x for x,_ in rising])
            self.assertEqual(sorted(h for _,h in shuffled),[h for _,h in rising])
            self.assertEqual(tuple(sorted(ss)),rr)
            for i,(x,h) in enumerate(shuffled):
                a,b=HEIGHT_BANDS[ss[i]]
                positions[i].add(ss[i])
                self.assertLessEqual(a,round(100*h))
                self.assertLessEqual(round(100*h),b)
        self.assertTrue(all(len(s)==7 for s in positions))
        for task in ("cat","walk"):
            a,b=[Run(dict(task=task,bar_order=k,high=True,height="varied")) for k in ("rise","shuffle")]
            xa=a.reset(seed=184)[0]
            xb=b.reset(seed=184)[0]
            self.assertEqual(a.key,b.key)
            np.testing.assert_array_equal(xa,xb)
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
            self.assertEqual(sorted(h for _,h in a.bars),sorted(h for _,h in b.bars))
            for env in a,b:
                for i,(_,h) in enumerate(env.bars):
                    gate=env.model.geom(f"gate{i}")
                    self.assertAlmostEqual(gate.pos[2]+gate.size[2],h)
                self.assertFalse(env.exposure.any())
                env.step(np.zeros(6,np.float32))
                np.testing.assert_array_equal(env.exposure[0],[1]*7)
                self.assertFalse(env.exposure[1:].any())
                env.data.qpos[0]=env.x0+env.bars[0][0]-2.75
                for _ in range(3):
                    env.step(np.zeros(6,np.float32))
                band=env.band_by_bar[0]
                np.testing.assert_array_equal(env.exposure[:,band],[1,1,3])
                self.assertEqual(env.exposure[1:].sum(),4)
                before=env.exposure.copy()
                env.reset(options=dict(key=90103,height="high"))
                env.step(np.zeros(6,np.float32))
                np.testing.assert_array_equal(env.exposure,before)
            self.assertEqual(a.bars,b.bars)

    def test_ablated_clock_is_only_a_measurement(self):
        # A long observation vector has both a base clock and products.
        cfg=dict(task="walk",high=True,wide=True,timing=True,landing=True,
                 phase=True,height_reference=.40,height_basis=.40,range_preview=True)
        full,sat=Run(cfg),Run(dict(cfg,clock_floor=.75))
        for e in full,sat:
            e.reset(options=dict(key=90105,height="varied",first_x=8.))
            e.data.qpos[0]=e.x0+5.4
            e.t=625
        np.testing.assert_array_equal(full.obs(),sat.obs())
        sat.t=2400
        np.testing.assert_array_equal(full.obs(),sat.obs())
        full.t=2400
        self.assertAlmostEqual(full.obs()[17],.04,places=6)
        self.assertEqual(sat.obs()[17],.75)
        u=np.zeros(6,np.float32)
        for t in (2400,2499):
            full.t=sat.t=t
            value,rv,done=full.step(u)[:3]
            held,rw,end=sat.step(u)[:3]
            self.assertNotEqual(value[17],held[17])
            self.assertEqual((rv,done),(rw,end))
            self.assertEqual(end,t==2499)
            for attr in ("qpos","qvel","ctrl"):
                np.testing.assert_array_equal(getattr(full.data,attr),getattr(sat.data,attr))
        for kwargs in (dict(task="walk",clock_floor=1.2),dict(task="physics",clock_floor=.75)):
            with self.assertRaises(AssertionError):
                Run(kwargs)

    def test_entry_pay_once_and_forward_only(self):
        e=Run(dict(task="walk",timing=True,high=True,range_preview=True,entry_reward=1200.))
        e.reset(options=dict(key=91106,height="high",first=.40))
        q=e.bars[0][0]-3.6
        e.data.qvel[:2]=(3.,1.2)
        e.data.qpos[0]=e.x0+q-.02
        self.assertEqual(e.entry_reward(0,q+.1),0.)
        e.data.qpos[0]=e.x0+q+.02
        self.assertEqual(e.entry_reward(0,q-.01),1200.)
        self.assertEqual(e.entry_reward(0,q-.01),0.)
        self.assertEqual(e.entry_reward(7,q-.01),0.)
        e.reset(options=dict(key=91106,height="high",first=.40))
        e.data.qvel[:2]=(3.,-1.5)
        e.data.qpos[0]=e.x0+q+.02
        self.assertTrue(0<e.entry_reward(0,q-.01)<100.)

    def test_energy_and_first_bar_stop(self):
        e=Run(dict(task="walk",energy=100,one_gate=.5))
        e.reset(options=dict(key=90101,height="high",first=.12))
        e.data.qvel[:]=0.
        e.data.qvel[1]=2.5
        self.assertEqual(e.vertical_cost(0),0.)
        e.data.qpos[0]=e.bars[0][0]+e.x0-1.
        self.assertAlmostEqual(e.vertical_cost(0),100*(2.5**2/(2*abs(e.gravity))-.16),places=7)
        e.data.qvel[1]=-2.5
        self.assertEqual(e.vertical_cost(0),0.)
        for train in (True,False):
            e.reset(options=dict(key=90101,height="high",first=.12))
            e.train=train
            e.t=298
            e.passages=[(0,950)]
            self.assertFalse(e.step(np.zeros(6))[2])
            self.assertEqual(e.step(np.zeros(6))[2],train)
        self.assertEqual(len(e.bars),7)

    def test_motion_input_matches_current_state(self):
        base=dict(task="walk",timing=True,high=True,landing=True)
        original=Run(base)
        more=Run(dict(base,momentum=True))
        opt=dict(key=90103,height="high",first=.4)
        for env in (original,more):
            env.reset(options=opt)
            env.data.qvel[:]=np.arange(9)*.2
        for seen in (False,True):
            if seen:
                for env in (original,more):
                    env.data.qpos[0]=env.bars[0][0]+env.x0-2.
            saved=state(more)
            old=original.obs()
            now=more.obs()
            np.testing.assert_array_equal(old,now[:99])
            np.testing.assert_array_equal(saved,state(more))
            ref=mj.MjData(more.model)
            ref.qpos[:]=more.data.qpos
            ref.qvel[:]=more.data.qvel
            mj.mj_forward(more.model,ref)
            mj.mj_subtreeVel(more.model,ref)
            self.assertAlmostEqual(float(now[103]),ref.subtree_angmom[1,1]/5.,places=5)
            if seen:
                np.testing.assert_allclose(now[99:107],now[107:115])
                np.testing.assert_allclose(now[115:],now[99:107]*.875)
                more.cue=.12
                np.testing.assert_allclose(more.obs()[115:],-now[115:])
                more.cfg["range_only"]=True
                self.assertFalse(more.obs()[115:].any())
            else:
                self.assertFalse(now[107:].any())

    def test_rotation_reward_changes_only_training_objective(self):
        base=dict(task="walk",timing=True,high=True,through=620,precision_weight=.3,ascent=40)
        legs=[Run(dict(base,air_balance=k)) for k in (0.,950.)]
        for env in legs:
            env.reset(options=dict(key=90103,height="high",first=.36))
            env.data.qpos[0]=env.bars[0][0]+env.x0-.05
            env.data.qpos[1]=1.8
            env.data.qvel[:]=0.
            env.data.qvel[0]=2.8
        results=[env.step(np.zeros(6)) for env in legs]
        np.testing.assert_array_equal(state(legs[0]),state(legs[1]))
        self.assertGreater(results[1][1],results[0][1])
        e=legs[1]
        self.assertEqual(e.clearance_reward(0,e.x-.1),0.)

    def test_timing_is_present_state_only(self):
        e=Run(dict(task="walk",timing=True,feel=True,enrich=True,high=True))
        o,_=e.reset(options=dict(key=90103))
        self.assertEqual(len(o),101)
        self.assertTrue((o[18:]==0).all())
        e.data.qpos[0]+=e.bars[0][0]-2.
        e.data.qvel[:]=np.linspace(.85,4.3,9)
        old=state(e)
        a=e.obs()[-44:]
        np.testing.assert_array_equal(old,state(e))
        mj.mj_forward(e.model,e.data)
        mj.mj_subtreeVel(e.model,e.data)
        speed,_,vz=e.data.subtree_linvel[1]
        com=e.data.subtree_com[1]
        self.assertAlmostEqual(a[0],(e.x0+e.bars[0][0]-com[0])/max(1.4,speed),places=6)
        self.assertAlmostEqual(a[1],(speed-3.)/2.,places=6)
        self.assertAlmostEqual(a[2],vz/3.,places=6)
        self.assertAlmostEqual(a[3],(com[2]-.90)/.35,places=6)
        self.assertAlmostEqual(sum(a[4:14]),1.,places=6)
        e.cue=.12
        b=e.obs()[-44:]
        e.cue=.40
        c=e.obs()[-44:]
        np.testing.assert_array_equal(b[:-10],c[:-10])
        self.assertGreater(float(c[-10:].sum()-b[-10:].sum()),1.7)
        e.cfg["range_only"]=True
        b=e.obs()
        e.cue=.12
        np.testing.assert_array_equal(b,e.obs())
        self.assertFalse(b[-10:].any())

    def test_height_products_preserve_earlier_readings(self):
        base=dict(task="walk",high=True,feel=True,timing=True,gain=1.5)
        a,b=Run(base),Run(dict(base,local=True,height_pose=True))
        for e in (a,b):
            o,_=e.reset(options=dict(key=90103,first=.42))
            self.assertTrue((o[18:]==0).all())
            e.data.qpos[0]+=e.bars[0][0]-2.3
        self.assertEqual(len(b.obs()),123)
        np.testing.assert_array_equal(a.obs(),b.obs()[:-38])
        np.testing.assert_allclose(b.obs()[-38:-19],b.obs()[-19:],atol=1.e-6)
        b.cue=.26
        self.assertFalse(b.obs()[-19:].any())
        b.cue=.10
        np.testing.assert_allclose(b.obs()[-38:-19],-b.obs()[-19:],atol=1.e-6)

    def test_anchored_features(self):
        cfg=dict(task="walk",timing=True,high=True)
        a,b=Run(cfg),Run(dict(cfg,height_reference=.4))
        for e in (a,b):
            obs,_=e.reset(options=dict(key=90103,first=.40))
            self.assertFalse(obs[18:].any())
            e.data.qpos[0]+=e.bars[0][0]-2.
        self.assertEqual(len(b.obs()),155)
        np.testing.assert_array_equal(a.obs(),b.obs()[:77])
        self.assertFalse(b.obs()[77:].any())
        b.cue=.1
        low=b.obs()
        np.testing.assert_allclose(low[:77],low[77:-1],atol=1.e-6)
        self.assertAlmostEqual(low[-1],1.)
        b.cfg["range_only"]=True
        a.cue=.26
        np.testing.assert_array_equal(b.obs()[:77],a.obs())

    def test_landing_clock(self):
        cfg=dict(task="walk",high=True,feel=True,timing=True,local=True,height_pose=True)
        a,b=Run(cfg),Run(dict(cfg,landing=True))
        for env in (a,b):
            env.reset(options=dict(key=90103,first=.18))
            env.data.qpos[0]+=env.bars[0][0]-2.6
        np.testing.assert_array_equal(a.obs(),b.obs()[:-22])
        self.assertFalse(b.obs()[-22:].any())
        b.t=100
        b.next=1
        b.data.qpos[0]=b.x0+b.bars[0][0]+.9
        b.passages.append((0,350))
        self.assertAlmostEqual(b.obs()[-3],.1)
        self.assertAlmostEqual(b.obs()[-2],.9)
        b.t=239
        self.assertFalse(b.obs()[-22:].any())

    def test_sample_bands_only_change_practice(self):
        e=Run(dict(task="walk",high=True,bars_cm=[10,42],bands_cm=[[10,14],[37,42]]))
        e.reset(seed=12)
        self.assertTrue(all(h<=.14 or .37<=h<=.42 for x,h in e.bars))
        e.reset(options=dict(key=90101))
        self.assertTrue(all(.3<=h<=.42 for x,h in e.bars))

    @unittest.skipUnless((DATA/"starts/step/manifest.json").exists(),"optional landing reset archive")
    def test_exact_landing_and_fresh_start(self):
        from landing_states import pool
        from approach_states import state
        cfg=dict(task="walk",landing=True,timing=True,high=True,beyond=340,bars_cm=[13,42],
                 landings=str(DATA/"starts/step"),fraction=1.)
        k,t,p,z,h=pool(cfg["landings"])
        e=Run(cfg)
        o,_=e.reset(seed=110)
        idx=int(np.flatnonzero(k==e.key)[0])
        np.testing.assert_array_equal(state(e),z[idx])
        self.assertEqual((e.t,e.passages,e.next,e.after,e.bars[0][1]),(int(t[idx]),[(0,int(p[idx]))],1,[(0,int(t[idx])+35)],h[idx]))
        self.assertTrue(o[-22:].any())
        o,_=e.reset(options=dict(key=90101,height="high"))
        self.assertEqual((e.key,e.t,e.next,e.after,e.passages),(90101,0,0,[],[]))
        self.assertTrue((o[18:]==0).all())

    def test_whole_course_terminal_bonus(self):
        for clear in (True,False):
            e=Run(dict(task="cat",high=True,finish_bonus=40.))
            e.reset(options=dict(key=90101,height="high"))
            # Synthetic scorekeeper boundary. The dynamics still step.
            e.t=e.limit-2
            e.next=len(e.bars)
            e.passed=set(range(e.next))
            if not clear:
                e.hits={2}
            for expected in (0,40 if clear else 0):
                x=e.x
                _,r,done,_,_=e.step(np.zeros(6))
                self.assertAlmostEqual(r-(e.x-x),expected)
            self.assertTrue(done)

    def test_clean_progress_paid_once(self):
        e=Run(dict(task="walk",high=True,through=600,precision_weight=.25,ascent=110))
        e.reset(options=dict(key=90103))
        x=e.bars[0][0]
        e.data.qpos[0]+=x
        e.data.qpos[1]+=.45
        self.assertGreater(e.clearance_reward(0,x-.05),0.)
        self.assertEqual(e.clearance_reward(0,x-.05),0.)
        e.data.qpos[0]+=.1
        e.hits.add(0)
        self.assertEqual(e.clearance_reward(0,x),0.)

    def test_long_exhibition_uses_its_last_five_seconds(self):
        e=Run(dict(task="physics",parent=True),seconds=40)
        e.reset(options=dict(key=90103,event="moon"))
        e.t=e.limit
        samples=np.zeros((e.limit,3))
        samples[1990:2400:2]=(.2,1.,0.)
        samples[1991:2400:2]=(-.2,0.,1.)
        x=(np.arange(e.limit+1)/125)**2
        info,_=body_metrics(e,[],x,samples)
        self.assertGreater(info["changes"],0)
        self.assertEqual(info["late"],0)
        self.assertEqual(info["post2"],26**2-24**2)

    def test_pre_cue_snapshot_different_heights(self):
        f,cfg=spec("physics","Walker")
        cfg=dict(cfg,task="walk",high=True)
        a,b=Run(cfg),Run(cfg)
        u=actor(f)
        o,_=a.reset(options=dict(key=90101,first=.12))
        b.reset(options=dict(key=90101,first=.40))
        while a.bars[0][0]-a.x>=3.6:
            o,_,done,_,_=a.step(u(o))
            self.assertFalse(done)
        put(b,a.t,state(a))
        for _ in range(10):
            act=u(o)
            o,*_=a.step(act)
            b.step(act)
            np.testing.assert_array_equal(state(a),state(b))


if __name__=="__main__":
    unittest.main()
