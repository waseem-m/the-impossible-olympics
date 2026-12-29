"""Regression cases for the second ETA observer revision. Synthetic data only."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest

from . import accuracy, app, follow, forecast, graph, observe, view
from .test_isolation import fixture, write


class Corrections(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.now = follow.cut(28, 18)
        self.c, self.v, self.a = fixture(self.root, self.now)
        self.cache = {}
        self.s, self.rows = observe.read_inputs(self.root, self.cache, self.now)

    def sample(self, name, age, when, sec=100, inc=102400):
        path = self.v/name/'progress.json'
        write(path, dict(age=age, increment=inc, seconds=sec))
        os.utime(path, (when, when))

    def test_terminal_write_purges_the_entire_career(self):
        name = 'ancestry/generic/1'
        self.sample(name, 200000, self.now)
        observe.read_training(self.s, self.v, self.cache, self.now)
        self.assertIn('wide', self.s['rates'])
        self.sample(name, 3145728, self.now+300)
        observe.read_training(self.s, self.v, self.cache, self.now+300)
        self.assertNotIn('wide', self.s['rates'])
        self.assertEqual(self.s['ages']['generic/1'], 3145728)

    def test_active_peer_survives_completion_and_legacy_cache(self):
        self.cache['rate_samples'] = {'wide': [[self.now-5, 3000000, 1000]]}
        self.sample('ancestry/generic/1', 3145728, self.now)
        self.sample('ancestry/generic/2', 200000, self.now, sec=128)
        observe.read_training(self.s, self.v, self.cache, self.now)
        self.assertAlmostEqual(self.s['rates']['wide'], (7200*1080+102400)/(7200+128))
        observe.read_training(self.s, self.v, self.cache, self.now+901)
        self.assertNotIn('wide', self.s['rates'])

    def test_phase_boundary_and_resume(self):
        name = 'common/training/Mix2-w256/209101'
        self.sample(name, graph.START-200000, self.now)
        observe.read_training(self.s, self.v, self.cache, self.now)
        self.assertIn('I-256', self.s['rates'])
        self.sample(name, graph.START, self.now+300)
        observe.read_training(self.s, self.v, self.cache, self.now+300)
        self.assertNotIn('I-256', self.s['rates'])
        self.assertNotIn('II-256', self.s['rates'])
        self.sample(name, graph.START+102400, self.now+600)
        observe.read_training(self.s, self.v, self.cache, self.now+600)
        self.assertNotIn('I-256', self.s['rates'])
        self.assertAlmostEqual(self.s['rates']['II-256'], (7200*1049+102400)/7300)

    def test_prior_interval_cannot_overwrite_wide_or_access(self):
        # At the last snapshot Wide is the only remaining prerequisite. That
        # tells us nothing about the composition of past 'prior' work.
        s = self.s
        s.update(wide_only=True, rates={'wide':950., 'access':1020.})
        rows = []
        for i in range(31):
            rows.append(dict(s['snap'], at=self.now+180*i, decisions=4000000*i,
                             worker_seconds={'prior':3780*min(i,10),
                                             'access':3780*max(i-10,0)}))
        s['snap'] = rows[-1]
        observe.timings(s,rows)
        self.assertEqual(s['rates'], {'wide':950., 'access':1020.})
        s['rates'] = {}
        observe.timings(s, rows)
        self.assertFalse(s['rates'])

    def test_access_finished_and_active(self):
        self.s['snap']['done']['reset'] = [0, 56623104]
        rel, _ = next(observe.access_paths())
        parent = self.v/'ancestry/access'/rel
        for age, t in [(100000,self.now), (400000,self.now+300)]:
            p = parent/'recover'/f'{age}.json'
            write(p,{})
            os.utime(p,(t,t))
            observe.read_training(self.s,self.v,self.cache,t)
        self.assertIn('access',self.s['rates'])
        write(parent/'done.json',{})
        observe.read_training(self.s,self.v,self.cache,self.now+600)
        self.assertNotIn('access',self.s['rates'])

    def test_waiting_null_and_recovery(self):
        # The dispatcher emits this before it can open the diagnostic ledger.
        p = self.a/'final-endpoint-diagnostic-v1/status.json'
        write(p, dict(at=self.now, stage='waiting', reason='Waiting for Arena restoration',
                      done=None, total=528, slots=0, active=0))
        s, rows = observe.read_inputs(self.root, {}, self.now)
        s['route'] = ()
        app.update_panel(s, {}, [])
        row = forecast.report(s,rows,[],accuracy.backtest(rows,[]))
        self.assertIsNotNone(row['stages'][0]['eta'])
        self.assertIsNone(row['telemetry']['diagnostic_batches'])
        self.assertIn('pending',row['stages'][-2]['note'])
        self.assertNotIn('0 / 8,448',row['stages'][-2]['note'])
        self.assertIsNotNone(row['stages'][-1]['eta'])
        for printer in (view.markdown,lambda row,scores:view.html_page(row,[],scores)):
            self.assertIn('Waiting for Arena restoration',printer(row,{}))
        history = [dict(row,telemetry=dict(row['telemetry'],diagnostic_batches=132)),row]
        app.update_panel(s,{},history)
        # An unscoped old count cannot describe a future handoff. The
        # positively bound restart case is exercised in test_diagnostic313.
        self.assertNotIn('last_known_batches',s['after'])
        write(p,dict(at=self.now+300,stage='score-1',done=140,total=528))
        state = observe.presentation(self.a,self.now+300)
        self.assertEqual(state['endpoint']['done'],140)

    def test_invalid_diagnostic_count_never_claims_completion(self):
        for count in (-1,529,5.5,True,None):
            write(self.a/'final-endpoint-diagnostic-v1/status.json',
                  dict(at=self.now,stage='complete',done=count,total=528))
            self.s['after'] = observe.presentation(self.a,self.now)
            stages,_ = follow.evidence(self.s,[self.now]*3,[])
            self.assertIsNone(stages[-1]['eta'])
            self.assertIsNotNone(stages[1]['eta'])

    def test_operational_deadlines_across_the_graph(self):
        # A late final fit misses the training window even though scoring still fits.
        s = self.s
        s['route'] = ()
        s['slots'] = 21
        b,_,_,_ = forecast.estimate(s)
        offset = follow.TRAIN+1-b['training'][0]
        s['now'] += offset
        for sensor in ('snap','grant','gates'):
            s[sensor]['at'] += offset
        row = forecast.report(s,self.rows,[],accuracy.backtest(self.rows,[]))
        stages = {r['name']:r for r in row['stages']}
        self.assertLess(stages[follow.PACKAGE]['eta'],follow.CLOSE)
        self.assertLess(stages[follow.PUBLISH]['eta'],follow.TALK)
        for name in (forecast.TRAINING,'Critic III',follow.PACKAGE,follow.PUBLISH):
            self.assertIsNotNone(stages[name]['eta'])
            self.assertEqual(stages[name]['feasibility'],'infeasible')
        self.assertNotEqual(stages['Final Robustness']['feasibility'],'infeasible')
        for _,name,_,_,_,risk in view._deadlines(row):
            if name in (follow.PACKAGE,follow.PUBLISH):
                self.assertNotEqual(risk,'Within deadline')

    def test_panel_scoring_miss_survives_later_freeze(self):
        s = self.s
        s['route'] = ()
        s['slots'] = 21
        b,_,_,_ = forecast.estimate(s)
        offset = follow.cut(30,16,45)-b['review/package'][0]
        s['now'] += offset
        for sensor in ('snap','grant','gates'):
            s[sensor]['at'] += offset
        s['after']['refresh'] = s['now']
        row = forecast.report(s,self.rows,[],accuracy.backtest(self.rows,[]))
        stages = {r['name']:r for r in row['stages']}
        self.assertLess(stages[follow.PANEL]['eta'],follow.FREEZE)
        self.assertGreater(stages['Panel scoring']['eta'],follow.cut(30,17,30))
        self.assertEqual(stages[follow.PANEL]['feasibility'],'infeasible')
        self.assertEqual(stages[follow.DIAG]['feasibility'],'infeasible')
        self.assertNotEqual(stages[follow.PUBLISH]['feasibility'],'infeasible')
        for _,name,_,_,_,risk in view._deadlines(row):
            if name==follow.PANEL:
                self.assertNotEqual(risk,'Within deadline')

    def test_spacing_replay_and_release_dependencies(self):
        jobs = graph.build(self.s,())
        nodes = {j.key:j for j in jobs}
        self.assertIn('view/spacing',nodes['review/package'].deps)
        self.assertIn('spacing/complete',nodes['view/spacing'].deps)
        self.assertGreater(nodes['view/spacing'].seconds,0)
        self.assertEqual(nodes['view/spacing'].rank,20)
        self.assertIn('audit/historical',nodes['review/package'].deps)
        self.assertIn('events/v2',nodes['events/v2/dev/jobs'].deps)
        self.assertIn('earlier',nodes['events/v2'].deps)
        curves = [k for k in nodes if k.startswith('curve/')]
        self.assertEqual(len(curves),170)
        self.assertTrue(all('view/anchors' in nodes[k].deps for k in curves))
        self.assertTrue(set(curves) <= set(nodes['catalogue/III'].deps))
        self.assertTrue(set(curves) <= set(nodes['review/package'].deps))
        self.s['done']['view/spacing']=self.now
        self.assertEqual(next(j for j in graph.build(self.s,()) if j.key=='view/spacing').count,0)

    def test_prospective_graph_legacy_and_short_are_distinct(self):
        issued = {'at':10, 'asof':0, 'decisions':0, 'prediction':13, 'graph_30m':9,
                  'short_30m':15, 'legacy':9999999, 'legacy_30m':12}
        rows = [dict(at=1800,decisions=18000)]
        history = [issued, dict(issued,at=1810,asof=1800,decisions=18000)]
        data = accuracy.backtest(rows, history)
        self.assertEqual(data['prospective']['mae'],3)
        metrics = data['prospective_by_model']
        for k,error in [('issued',3),('graph',1),('short',5),('legacy',2)]:
            self.assertEqual((metrics[k]['n'],metrics[k]['mae']),(1,error))
        self.assertEqual(data['prospective_matched']['graph']['n'],1)
        partial = dict(issued,short_30m=None,legacy_30m=None,graph_30m=0)
        scores = accuracy.backtest(rows,[partial])['prospective_by_model']
        self.assertEqual(scores['legacy']['n'],0)
        self.assertEqual(scores['graph']['mae'],10)
        self.assertEqual(scores['short']['n'],0)

    def test_spacing_is_a_real_barrier_even_when_other_reports_are_done(self):
        jobs = graph.build(self.s, ())
        self.s['done'].update({j.key: self.now for j in jobs
                               if j.key not in ('review/package','view/spacing')})
        end, _ = graph.run(graph.build(self.s, ()), 21)
        self.assertEqual(end['review/package'], 45 + 420)
        self.s['done']['view/spacing'] = self.now
        end, _ = graph.run(graph.build(self.s, ()), 21)
        self.assertEqual(end['review/package'], 420)

    def test_spacing_reroute_and_native_screen_dependencies(self):
        def accept(task):
            write(self.c/'receipts'/(sha256(task.encode()).hexdigest()+'.json'), {})
        accept('spacing/route-0')
        accept('spacing/1/Fast/0')
        groups = {split:dict(mode='sd', split=split, count=10, entries={'p':{'i':'runner'}})
                  for split in ('dev', 'validation')}
        write(self.v/'native/earlier.json', dict(design=groups))
        observe.workload(self.s, self.c, self.v, self.cache)
        self.assertEqual(self.s['gap'], 19)
        nodes = {j.key:j for j in graph.build(self.s, ())}
        self.assertEqual(nodes['spacing/complete'].deps, ('spacing/route-1',))
        self.assertIn('screens', nodes['earlier/0'].deps)
        self.assertNotIn('screens', nodes['earlier/1'].deps)
        write(self.v/'common/route.json', {})
        observe.workload(self.s, self.c, self.v, self.cache)
        self.assertEqual(self.s['gap'], 0)

    def test_training_late_bound_risk_propagates_without_cancelling_point_estimate(self):
        names = [*forecast.LABELS.values(), follow.PUBLISH, 'Panel scoring', follow.PANEL,
                 'Diagnostic scoring', follow.DIAG]
        stages = {k:dict(name=k, note='', state='projected', eta=self.now, high=self.now+1)
                  for k in names}
        stages[forecast.TRAINING]['high'] = follow.TRAIN + 100
        forecast.feasibility(list(stages.values()), {}, self.now, follow.cut(30,17,30))
        for k in (follow.PACKAGE, follow.PUBLISH, follow.PANEL, follow.DIAG):
            self.assertEqual(stages[k]['feasibility'], 'at risk')
            self.assertEqual(stages[k]['eta'], self.now)
            self.assertEqual(stages[k]['constraint']['stage'], forecast.TRAINING)
        self.assertEqual(stages['Earlier comparisons']['feasibility'], 'feasible')

    def test_legacy_history_needs_exact_origin_and_separate_versions(self):
        old = dict(at=1, asof=0, decisions=0, graph_30m=11, prediction=8)
        issued = dict(at=1801, asof=1800, decisions=18000, decision_model='eta-v2',
                      graph_30m=5, short_30m=6, prediction=7, legacy_30m=4)
        rows = [dict(at=0, decisions=0, training_rates=[5,6], grant={'corrected':2}),
                dict(at=3600, decisions=36000)]
        scores = accuracy.backtest(rows, [old, issued])
        self.assertEqual(scores['prospective_by_model']['legacy']['mae'], 4)
        self.assertEqual(scores['prospective_matched']['graph']['n'], 1)
        self.assertEqual(scores['prospective_by_revision']['eta-v1']['graph']['mae'], 1)
        self.assertEqual(scores['prospective_by_revision']['eta-v2']['graph']['mae'], 5)
        rows[0]['at'] += 1
        self.assertEqual(accuracy.backtest(rows, [old,issued])['prospective_by_model']['legacy']['n'], 1)
