"""Residual dispatcher, causal sampling and private/public barriers, on fixtures only."""
from pathlib import Path
import tempfile
import unittest

from . import accuracy, app, capacity, follow, forecast, observe, parallel
from .test_isolation import fixture, write


class Residual(unittest.TestCase):
    def setUp(self):
        self.now=follow.cut(29,15)
        self.p=dict(panel={},count=36288-16*24,panel_unit=9.,observed_active=3)

    def test_capacity_exhaustion_releases_and_restores(self):
        p=self.p
        self.assertFalse(parallel.project(p,self.now,[],0))
        plan=parallel.project(p,self.now,[(0,3600,0)],21,allow_tail=False)
        self.assertIsNone(plan['score'])
        self.assertEqual(plan['panel']['60'],p['count'])
        self.assertEqual(plan['workers']['60'],0)
        plan=parallel.project(p,self.now,[(0,6,3),(6,120,0),(120,240,4)],21)
        self.assertGreater(plan['score'],self.now+120)
        self.assertEqual(plan['panel']['15'],36288)
        self.assertTrue(all(b<=6 or a>=120 for a,b,n in plan['background']))
        self.assertAlmostEqual(sum((b-a)*n for a,b,n in plan['background']),24*9)

    def test_no_partial_or_duplicated_wave(self):
        p=dict(self.p,count=36272,observed_active=21,panel_unit=10.)
        result=parallel.project(p,self.now,[(0,895,0),(895,900,8)],21)
        self.assertEqual(result['panel'],{'15':36272,'30':36288,'60':36288})
        self.assertEqual(result['score'],self.now+905)
        self.assertEqual(result['background'],[(895,905,1)])
        self.assertFalse(parallel.project(dict(p,count=None),self.now,[],21))
        with self.assertRaises(ValueError):
            parallel.project(dict(p,count=36271),self.now,[],21)

    def test_estimate_cannot_create_completion(self):
        p=dict(self.p,estimated_count=36272)
        small=parallel.project(p,self.now,[],21)
        slow=parallel.project(p,self.now,[],21,1.65)
        self.assertLess(self.now,small['score'])
        self.assertGreater(slow['score'],small['score'])
        self.assertEqual(p['count'],35904)

    def test_concurrent_before_package_but_release_after(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,a=fixture(Path(tmp),self.now)
            p=observe.presentation(a,self.now)
        p.update(self.p,concurrent=True,retired=True,qualified=True,trial=True)
        t=self.now+3600
        row=follow.timeline(p,self.now,t,21,1,[(0,3600,9)])
        self.assertLess(row['Panel scoring'],t)
        self.assertGreaterEqual(row['Panel drainage'],t)
        self.assertGreater(row[follow.PANEL],row['Panel drainage'])
        self.assertGreater(row['Diagnostic scoring'],max(row[follow.PANEL],row['Arena restoration']))
        self.assertGreater(row[follow.DIAG],row['Diagnostic scoring'])

    def test_package_miss_never_backdates_scoring(self):
        names=[*forecast.LABELS.values(),follow.PUBLISH,'Panel scoring',follow.PANEL,
               'Panel drainage','Arena restoration','Diagnostic scoring',follow.DIAG]
        stages={k:dict(name=k,state='projected',eta=self.now,high=self.now,note='') for k in names}
        stages[forecast.TRAINING].update(eta=follow.TRAIN+1,high=follow.TRAIN+1)
        forecast.feasibility(list(stages.values()),{},self.now,follow.FREEZE,True)
        self.assertNotEqual(stages['Panel scoring']['feasibility'],'infeasible')
        for k in (follow.PACKAGE,'Panel drainage',follow.PANEL,follow.DIAG):
            self.assertEqual(stages[k]['feasibility'],'infeasible')


class Readings(unittest.TestCase):
    def setUp(self):
        self.now=t=follow.cut(29,15)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.c,_,self.a=fixture(self.root,t)
        self.ex=self.a/'execution-v2'
        self.g=dict(at=t,corrected=6,target=6,supplementary=10,visual=0,
                    generic=0,healthy=True,pid=21,epoch='alpha',critic_requested=0)
        self.d=dict(at=t,epoch='alpha',owner=[21],active=10,residual=15,stage='full')
        write(self.c/'grant.json',self.g)
        write(self.ex/'status.json',self.d)
        write(self.ex/'retired.json',dict(mode='retired-residual-v1'))
        for item in ('transferred','approved.json','first-verified.json'):
            write(self.ex/item,{})

    def sample(self):
        return capacity.sample(self.root,lambda:self.now)

    def test_unexpected_generic_and_invalid_overcommit(self):
        for g in (dict(generic=1),dict(generic_budget=1),dict(supplementary=16)):
            write(self.c/'grant.json',dict(self.g,**g))
            sample=self.sample()
            self.assertIsNone(sample['workers'])
            s,rows=observe.read_inputs(self.root,{},self.now)
            self.assertTrue(s['after']['concurrent'])
            row=forecast.report(s,rows,[],accuracy.backtest(rows,[]))
            self.assertTrue(row['warnings'])
            self.assertIsNone(row['stages'][-1]['eta'])
            self.assertEqual(row['projected'],{})

    def test_ownership_and_staleness(self):
        self.assertEqual(self.sample()['workers'],10)
        for change in (dict(epoch='next'),dict(owner=[22]),dict(active=8),
                       dict(at=self.now+1),dict(at=self.now-15)):
            write(self.ex/'status.json',dict(self.d,**change))
            self.assertIsNone(self.sample()['workers'])
        write(self.ex/'status.json',dict(self.d,active=0,residual=0))
        write(self.c/'grant.json',dict(self.g,supplementary=0,corrected=21))
        self.assertEqual(self.sample()['workers'],0)

    def test_post_drain_uses_endpoint_workers_even_during_wait(self):
        write(self.ex/'panel-drained.json',dict(at=self.now-2))
        write(self.ex/'status.json',dict(self.d,active=0))
        write(self.a/'final-endpoint-diagnostic-v1/status.json',
              dict(at=self.now,stage='waiting',done=None,active=10))
        r=self.sample()
        self.assertEqual((r['phase'],r['workers'],r['diagnostic']),('diagnostic',10,None))

    def test_windows_not_publication_or_forecast_intervals(self):
        samples=[dict(at=t,version=capacity.VERSION,phase='panel',workers=4,total=21,
                      epoch='A',panel=None) for t in range(60,1500,60)]
        for i in (3,4,5):
            samples[i].update(panel=0,start=60,verified_at=180)
        samples[16].update(panel=3840,start=660,verified_at=780)
        samples[17].update(panel=4608,start=1000,verified_at=1090)
        # A refresh beginning before the previous verification is unusable.
        samples[18].update(panel=4608,start=720,verified_at=960)
        self.assertEqual(capacity.windows(samples,'panel',960),[(60,180,0,240)])
        seen=capacity.windows(samples,'panel',1200)
        fit=capacity.service(samples,seen,'panel')
        self.assertEqual(fit['intervals'],1)
        self.assertEqual(fit['unit'],10)
        self.assertEqual((fit['low'],fit['high']),(8,12))
        p=dict(refresh=660,verified_at=780,count=3840,drain=None)
        s=dict(now=1020,after=p)
        capacity.prepare(s,samples,{})
        self.assertEqual(p['published_at'],1020)
        self.assertGreater(p['estimated_count'],p['count'])
        self.assertEqual(s['capacity']['direct'],3840)

    def test_estimated_worker_seconds_require_coverage(self):
        r=lambda t,n,e='A':dict(at=t,workers=n,total=n,epoch=e)
        data=[r(0,14),r(60,2),r(180,2),r(240,3,'B')]
        m=capacity.exposure(data,0,240)
        self.assertEqual((m['seconds'],m['low'],m['high'],m['coverage']),(480,120,840,.25))
        peers={'a':dict(kind='III-256',samples=[(60,60000,60),(180,60000,60),(300,60000,60)])}
        self.assertEqual(capacity.occupancy(data,peers),[('III-256',8.,1000.,60.)])

    def test_private_counts_do_not_certify_handoff(self):
        s,_=observe.read_inputs(self.root,{},self.now)
        p=s['after']
        p.update(count=36288,refresh=self.now-10,verified_at=self.now-3,cohorts=0)
        data=[dict(at=self.now-1,phase='panel',panel=36288,start=p['refresh'],
                   verified_at=p['verified_at'],version=capacity.VERSION)]
        capacity.prepare(s,data,{})
        app.update_panel(s,{},[])
        held,_=follow.evidence(s,[self.now+300]*3,[])
        self.assertIsNone(held[1]['eta'])  # The fixture's slower forecast misses the reserve.
        s['snap']['slower']['all']=self.now+3600
        stages,_=follow.evidence(s,[self.now+300]*3,[])
        self.assertEqual(stages[0]['state'],'complete')
        self.assertNotEqual(stages[1]['state'],'complete')
        self.assertGreater(stages[1]['eta'],self.now+300)
