import json
import tempfile
import unittest
from pathlib import Path
from hashlib import sha256

from . import accuracy, forecast, follow, graph, observe
from .test_isolation import fixture, write


class Schedule(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = follow.cut(28,18)
        self.c,self.v,self.a = fixture(self.root,self.now)
        self.s,self.rows = observe.read_inputs(self.root,{},self.now)

    def report(self,history=()):
        return forecast.report(self.s,self.rows,history,accuracy.backtest(self.rows,history))

    def test_fixed_grid_each_route(self):
        keys = None
        for route in graph.ROUTES:
            jobs = graph.build(self.s,route)
            measured = {j.key for j in jobs if j.key.startswith('measure/')}
            self.assertEqual(len(measured),510)
            self.assertEqual(len(jobs),len({j.key for j in jobs}))
            self.assertEqual(sum(j.training*j.count for j in jobs if j.key.startswith('fit/')),69*graph.START)
            self.assertEqual(sum(j.training*j.count for j in jobs if j.key.startswith('fit/') and j.key.split('/')[1].endswith('256')),18*graph.START)
            self.assertEqual(measured,keys or measured)
            keys = measured
            self.assertEqual(sum('decide/I' in j.deps for j in jobs if j.key.startswith('fit/')),48 if route else 0)
            ends,_ = graph.run(jobs,21)
            self.assertLess(ends['complete/Final'],ends['decide/I'])
            self.assertLessEqual(ends['decide/I'],ends['seal/I'])
            self.assertLess(ends['complete/I'],ends['complete/II'])
            self.assertLess(ends['complete/II'],ends['complete/III'])
            self.assertLess(ends['native'],ends['review/package'])
            self.assertLess(ends['complete/III'],ends['review/package'])

    def test_live_rate_excludes_finished_and_stale(self):
        a = self.v/'ancestry/generic'
        for k,age,sec in [('1',3145728,20),('2',210000,40),('3',210000,100)]:
            p = a/k/'progress.json'
            write(p,dict(age=age,increment=102400,seconds=sec))
            import os
            t = self.now-(5000 if k=='2' else 10)
            os.utime(p,(t,t))
        s,rows = observe.read_inputs(self.root,{},self.now)
        self.assertLess(s['rates']['wide'],1080)
        self.assertGreater(s['rates']['wide'],1024)
        self.assertEqual(s['ages']['generic/1'],3145728)
        with self.assertRaises(ValueError):
            observe.read_training(s,self.v,dict(seen={'generic/3':[0,500000]}),self.now)

    def test_bounded_nonpreemptive_resource_and_wait(self):
        j = graph.Job
        queue = [j('x',2,12,(),3,'Recent training',120),
                 j('y',1,3,(),1,'Provisional'),j('z',0,0,('x','y'),0,'Provisional')]
        ends,cost = graph.run(queue,2)
        self.assertEqual(ends['z'],24)
        self.assertEqual(ends['y'],3)
        self.assertEqual(ends['short_rate'],.2)
        self.assertEqual(sum(cost.values()),39)
        with self.assertRaises(ValueError):
            graph.run(queue,0)
        with self.assertRaises(ValueError):
            graph.run(queue,22)
        with self.assertRaises(ValueError):
            graph.run([j('x',0,1,('y',),1,'Test')],1)

    def test_depth_longer_without_more_work(self):
        no = graph.run(graph.build(self.s,()),21)[0]
        alt = graph.run(graph.build(self.s,('Mix2',256)),21)[0]
        self.assertGreater(alt['complete/I']-no['complete/I'],2*3600)
        self.assertGreater(alt['review/package'],no['review/package'])

    def test_zero_or_stale_blocks(self):
        for changes in (dict(at=self.now-140),dict(healthy=False),dict(corrected=0),
                        dict(visual=21,corrected=0)):
            base = self.s['grant']
            self.s['grant'] = dict(base,**changes)
            row = self.report()
            self.assertTrue(row['warnings'])
            self.assertIsNone(row['stages'][0]['eta'])
            self.assertIsNone(row['stages'][-1]['eta'])
            self.s['grant']=base
        self.s['gates']['passed'].pop()
        self.assertIsNone(self.report()['stages'][0]['eta'])

    def test_registered_counts_and_cached_reuse(self):
        common = self.v/'common'
        write(common/'archive.json',['A','B','C'])
        write(common/'validation.json',['A','B','kid'])
        write(common/'extension.json',dict(extend=['Fast',128]))
        self.s['snap']['workload']['I'] = dict(blocks=73,sealed=True)
        for task in ('screen/A','validate/B'):
            write(self.c/'receipts'/(sha256(task.encode()).hexdigest()+'.json'),{})
        observe.workload(self.s,self.c,self.v,{})
        self.assertEqual((self.s['screen'],self.s['validation']),(2,1))
        self.assertEqual(self.s['blocks'],{'I':73})
        self.assertEqual(len(self.report()['scenarios']),1)

    def test_separate_closure_and_publication(self):
        self.s['done']['review/package'] = self.now-100
        self.s['snap']['phase'] = 'mandatory studies verified'
        self.s['snap']['expected']['all']=self.s['snap']['slower']['all']=self.now-99
        self.s['grant']['corrected'] = 0
        self.s['failure'] = {'attempts':3}
        row = self.report()
        stages = {s['name']:s for s in row['stages']}
        self.assertEqual(stages[follow.PACKAGE]['state'],'complete')
        self.assertEqual(stages[follow.PUBLISH]['state'],'blocked')
        self.assertGreater(stages[follow.PANEL]['eta'],self.now)
        self.s['posted'] = self.now-25
        self.assertEqual(next(s['state'] for s in self.report()['stages'] if s['name']==follow.PUBLISH),'complete')

    def test_paired_attribution_and_ranges(self):
        self.s['route'] = ()
        old = self.report()
        self.s['rates']['wide']=1150
        self.s['grant']['visual']=2
        self.s['grant']['corrected']=19
        self.s['validation']=450
        self.s['route']=('Living2',128)
        self.s['now']+=100
        row = self.report([old])
        self.assertAlmostEqual(sum(row['attribution'].values()),row['stages'][0]['eta']-old['stages'][0]['eta'])
        self.assertIn('Routing',row['attribution'])
        for item in row['stages']:
            self.assertLessEqual(item['low'],item['eta'])
            self.assertGreaterEqual(item['high'],item['eta'])

    def test_panel_and_independent_diagnostic(self):
        p = self.s['after']
        self.assertEqual(sum(follow.COHORTS)*28*16,36288)
        self.assertEqual(4*132*16,8448)
        p.update(restore=self.now-1,drain=self.now-2,reason='Manual restore',count=36288,cohorts=12)
        rows,stop = follow.evidence(self.s,[self.now]*3,[])
        self.assertEqual(rows[1]['state'],'complete')
        self.assertEqual(rows[-1]['state'],'blocked')
        self.assertEqual(stop,follow.cut(30,17,30))
        p['reason']='Scoring drained'
        rows,_ = follow.evidence(self.s,[self.now]*3,[])
        self.assertGreater(rows[-1]['eta'],self.now)
        p['endpoint'] = dict(stage='report-4',at=self.now,done=528)
        p['reports'] = [self.now-50]*3+[0]
        self.assertNotEqual(follow.evidence(self.s,[self.now]*3,[])[0][-1]['state'],'complete')
        p['reports'][-1]=self.now
        p['endpoint']['stage']='complete'
        self.assertEqual(follow.evidence(self.s,[self.now]*3,[])[0][-1]['state'],'complete')

    def test_windows_and_veto(self):
        c = follow.CHECKS[0]
        self.assertEqual(follow.window(c-960,180,900),c+180)
        self.assertEqual(follow.window(c-60,120,900),c+180)
        self.s['after']['reserve']=1200
        self.s['after']['veto']=True
        rows,stop = follow.evidence(self.s,[c]*3,[])
        self.assertEqual(stop,follow.cut(30,17,20))
        self.assertTrue(all(j['eta'] is None for j in rows))
        self.assertGreater(follow.batch_time(132,10,4),follow.batch_time(132,10,8))

    def test_access_individual_remaining_from_marker_names_only(self):
        rows = list(observe.access_paths())
        self.assertEqual((len(rows),sum(n for _,n in rows)),(14,56623104))
        base = self.v/'ancestry/access'
        name,n = rows[0]
        d = base/name/'recover'
        d.mkdir(parents=True)
        (d/'90000.json').write_text('unreadable packet body')
        (d/'82000.json').touch()
        (d/'92000.pt').touch()
        write(base/rows[1][0]/'done.json',{})
        self.assertEqual(observe.access_progress(self.v)[:2],[n-90000,0])

    def test_refresh_reserve_and_arena_yield(self):
        p = self.s['after']
        p.update(count=36288,cohorts=12,drain=self.now-2,restore=self.now-1,reason='Scoring drained')
        self.s['grant']['visual']=1
        rows,_ = follow.evidence(self.s,[self.now]*3,[])
        self.assertEqual(rows[-1]['state'],'blocked')
        self.assertEqual(rows[1]['state'],'complete')
        self.s['grant']['visual']=0
        rows,_ = follow.evidence(self.s,[self.now]*3,[])
        self.assertEqual(rows[-1]['state'],'conditional')
        p['withdrawn']=True
        self.assertIsNone(follow.evidence(self.s,[self.now]*3,[])[0][-1]['eta'])

    def test_unknown_route_and_partial_authorization(self):
        self.s['route']=('Other',512)
        with self.assertRaises(ValueError):
            self.report()
        self.s['route']=()
        self.s['authority']=False
        self.s['intent']=False
        row = self.report()
        self.assertIsNone(next(x for x in row['stages'] if x['name']=='Publication')['eta'])
        self.assertIsNotNone(row['stages'][0]['eta'])

    def test_measured_then_unavailable(self):
        snap=self.s['snap']
        snap['measurements']=168
        snap['worker_seconds']={'fit':240000,'measure':48000}
        snap['empirical_task_seconds'] = dict(graph.TIMES,screen=84)
        snap['workload'] = {k:dict(sealed=True,blocks=56) for k in graph.STUDIES}
        rows=[dict(snap,at=self.now-j*180,decisions=snap['decisions']-j*180*22000,
                   worker_seconds=dict(fit=240000-j*3200,measure=48000-j*80),
                   measurements=168-j) for j in range(21,-1,-1)]
        observe.timings(self.s,rows)
        self.assertEqual(self.s['throughput'],{'15':22000,'30':22000,'60':22000})
        self.assertEqual(self.s['times']['screen'],84)
        self.assertNotIn('confirm',self.s['times'])

    def test_reserved_capacity_and_storage(self):
        self.s['package_at']=self.now-100
        self.s['grant'].update(corrected=0,usage={'shared':29<<30,'local':68<<30})
        def panel():
            return follow.evidence(self.s,[self.now]*3,[])[0]
        self.assertIsNone(panel()[0]['eta'])
        self.s['grant']['usage']['shared']=60<<30
        self.assertIsNotNone(panel()[0]['eta'])
        self.s['grant']['target']=1
        self.assertIsNone(panel()[0]['eta'])
