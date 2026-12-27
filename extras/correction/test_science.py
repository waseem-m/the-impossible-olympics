"""Small reproductions use only development starts. No sealed test trajectories."""
from unittest import TestCase
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tier1.common import read
from tier1.obstacles import Track,card
from fixed_race import sim,lengths,courses
from finish_line import practice,data
from . import provenance as pv
from .cost import interval
ROOT=pv.EXTRAS.parents[1]
FIX=ROOT/'rl-fixed-distance/extras/results/artifacts/fixed-distance-v1'
DEPTH=ROOT/'rl-depth/extras/results/artifacts/critic-depth-v1'
def cat(sport,name):
    book=read(FIX/'registration.json')
    i=next(i for i in book['anchors']['cat-'+sport] if book['historical'][i]['name']==name)
    return i,book['historical'][i]

class Regressions(TestCase):
    def test_landing_clock(self):
        lane=Track('biped',card('spring')['cfg'])
        lane.begin(91,((6.,12),(13.,22),(20.,32)))
        r=lane.sensor
        for passed in (512,5999,6000,6001,8003):
            for offset in (0,100,400,545,600,777):
                now=passed+offset
                r.t=min(now//4,1500)
                r.data.time=now*.002
                r.passages=[]
                base=r.obs()
                r.passages=[(0,passed)]
                a=r.obs()
                self.assertEqual(a.shape,(413,))
                b=r.core_width
                age=offset*.002
                fade=max(0,min(1,(1.2-age)/.45))
                np.testing.assert_allclose(a[b-4:b-2],[fade,age*fade],atol=1e-6)
                np.testing.assert_array_equal(a[:b-22],base[:b-22])
                if now>6000:self.assertEqual(r.t,1500)
                if now<=6000 and now%4==0:self.assertEqual(age,(4*r.t-passed)*.002)

    def test_transient_fall_command_boundary_and_reward(self):
        i='Fast-w64-209101-20447232'
        folder=DEPTH/'training/Fast-w64/209101'
        r=data.snapshot(folder/'policy-20447232.json',i)
        actor=sim.load(r)
        for n in (1,2):
            row=next(x for x in data.rows(DEPTH,'dev',n,i) if x['key']==1744100005)
            q=practice.Practice(read(folder/'job.json'),4*(n-1))
            q.key=row['key'];q.tier=row['tier'];q.bars=tuple(map(tuple,row['layout']));q.active=[]
            obs=q.begin()
            for j in range(1,1501):
                obs,reward,done,cut,_=q.step(actor(obs))
                if done:break
                self.assertEqual(reward,0)
            self.assertEqual((j,q.space.e.stop,cut),(642,2565,False))
            self.assertEqual(reward,row['prefix']/(3*n))
            test=sim.jump(r,actor,row['key'],q.bars,12*n,line=n*24,native_sensors=True)
            self.assertEqual((test['commands'],test['finish'],test['prefix']),(642,False,row['prefix']))
            with self.assertRaises(RuntimeError):q.space.advance(np.zeros(6))

    def test_cat_timestamps_and_finish(self):
        i,r=cat('running','Blitz')
        ref=next(x for x in read(FIX/'dev/cat-running'/f'{i}.json')['rows'] if x['key']==1620500014)
        d=ref['distance']
        sections=tuple(courses.Section(q['start']/d,q['end']/d,q['law'],q['strength']) for q in ref['sections'])
        v=sim.run(r,sim.load(r),ref['key'],sections,d,40,True)
        self.assertEqual((v['fall_onset'],v['fall_confirmation']),(1327,1337))
        self.assertAlmostEqual(v['metres'],72.43921,4)
        self.assertEqual(v['trajectory_x'][1327],v['metres'])
        _,r=cat('hurdles','sprint/pace/896')
        seen=set()
        for n in (1,2):
            for key,tier in [(1722000000,'ordinary'),(1620500002,'nominal'),(1620500010,'ordinary')]:
                case=lengths.hurdles(key,'cat',tier,False,None,None,n)
                v=sim.jump(r,sim.load(r),key,case,30*n,line=n*80)
                if v['finish']:
                    self.assertEqual(v['prefix'],7*n)
                    self.assertIsNone(v['detection_tick'])
                else:
                    self.assertEqual(v['overlap_tick']+1,v['detection_tick'])
                    self.assertEqual(v['stop_tick'],v['detection_tick'])
                seen.add((n,v['overlap_tick']))
        self.assertEqual(seen,{(n,t) for n in (1,2) for t in (1217,305,None)})

    def test_near_finish(self):
        from sprint80.race import adjudicate
        ok=[dict(jump=True,passed=99,hit=-1)]
        for at,why in [(99,'fall'),(100,'fall'),(101,'legal')]:
            self.assertEqual(adjudicate(ok,100,at,100)['reason'],why)
        self.assertEqual(adjudicate(ok,101,None,100)['reason'],'timeout')
        self.assertEqual(adjudicate([dict(ok[0],hit=100)],100,None)['reason'],'hit')
        for tick in (99,100,101):
            v=sim.cat_events(SimpleNamespace(samples=[None]*3+[[(0,tick)]],stop=100,contacts=[(0,tick)],fall=None))
            self.assertEqual(v['detection_tick'],100 if tick==99 else None)
            self.assertEqual(v['overlap_tick'],tick if tick<101 else None)

    def test_stale_observation_and_receipt(self):
        with self.assertRaises(ValueError):pv.packet_ok({'semantics':'v1'})
        with self.assertRaises(ValueError):pv.validate_obs(np.zeros(413),np.ones(413))
        with self.assertRaises(ValueError):data.verify({'rows':[]},{},[],1)
        self.assertFalse(data.reusable())
        self.assertNotEqual(pv.digest(['dev',1]),pv.digest(['validation',1]))

    def test_cost_resume(self):
        with TemporaryDirectory() as tmp:
            from .ledger import atomic
            p=Path(tmp)
            for a,b,t in [(0,2,2),(0,4,5),(4,6,3),(6,8,4)]:
                atomic(p/'segments'/f'{b}.json',dict(age=b,started_age=a,seconds=t))
            self.assertEqual(interval(p,8),(0,12))
            atomic(p/'cost-4.json',{})
            self.assertEqual(interval(p,8),(4,7))

    def test_kl(self):
        from .kl import forward_kl
        import torch
        from torch.distributions import Normal,kl_divergence
        from hpo.fit import checkpoint_actor_source
        parent=read(DEPTH/'training/Fast-w64/209101/job.json')['parent']
        guide=checkpoint_actor_source(parent)
        x=torch.zeros(4,413)
        m=torch.ones(4,6);s=torch.zeros(6)
        q=guide
        for layer in ('mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net'):
            z=x if layer.endswith('.0') else y.tanh()
            y=z@q[layer+'.weight'].T+q[layer+'.bias']
        torch.testing.assert_close(forward_kl(guide,m,x,s),kl_divergence(
            Normal(y,q['log_std'].exp()),Normal(m,s.exp())).sum(-1))

    def test_ordinary_and_hard_support(self):
        from critic_study.confirm import summary
        for count in (0,14,19,20,33):
            point=dict(relative_speed=.04,finish_change=.1,joint=count)
            r=summary(dict(ordinary=point,hard=point,hard_warning=False,retained=True,strict=False,practical=True))
            self.assertEqual(r['hard_jointly'],count)
            self.assertEqual(r['hard_speed'] is None,count<20)
