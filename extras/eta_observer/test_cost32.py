"""Causal pricing and bounded active service on aggregate fixtures only."""
from copy import deepcopy
import json
import unittest

from . import barriers, forecast, graph, test_release313


class Costs(unittest.TestCase):
    def setUp(self):
        q=test_release313.Closeout()
        q.setUp()
        self.addCleanup(q.doCleanups)
        self.rows=q.history()
        self.s=q.s
        self.s.update(timing_cache={},timing_warnings=[],unpriced=[])

    def closeout(self):
        self.s.update(timing_warnings=[],unpriced=[])
        result=barriers.closeout(self.s,self.rows)
        json.dumps([result,self.s['timing_cache']],allow_nan=False)
        return result

    def append(self,at,**values):
        row=deepcopy(self.rows[-1])
        row.update(at=at)
        row['worker_seconds'].update(values)
        self.rows.append(row)

    def test_receipt_retains_provisional_price_without_counting_work(self):
        before=self.closeout()
        key='publication/III'
        package='review/package'
        self.s['done'][key]=1003
        pending=self.closeout()
        self.assertNotIn(key,pending)
        self.assertTrue(pending[package]['retained'])
        self.assertEqual(pending[package]['seconds'],before[package]['seconds'])
        self.assertEqual(pending[package]['summaries'],900+before[key]['seconds'])
        self.append(1008,publish=900+before[key]['seconds'])
        caught=self.closeout()
        self.assertAlmostEqual(caught[package]['seconds'],before[package]['seconds'])
        self.assertFalse(caught[package]['retained'])
        self.assertEqual(caught[package]['age'],2)
        self.assertNotIn(package,self.s['unpriced'])

    def test_reset_retains_last_supported_price_and_age_across_restart(self):
        before=self.closeout()
        self.s['timing_cache']=json.loads(json.dumps(self.s['timing_cache']))
        self.append(1008,publish=954)
        for _ in range(2):
            after=self.closeout()
            for key in ('publication/III','review/package'):
                self.assertEqual(after[key]['seconds'],before[key]['seconds'])
                self.assertEqual(after[key]['elapsed'],0)
                self.assertTrue(after[key]['retained'])
                self.assertEqual(after[key]['age'],110)
            self.assertNotIn('review/package',self.s['unpriced'])
            self.rows=self.rows[-2:]

    def test_duplicate_receipt_interval_not_split_later_segment_recovers(self):
        self.s['done']['publication/I']=195
        p=self.closeout()['publication/III']
        self.assertEqual([(v['stage'],v['seconds']) for v in p['observations']],[('II',640)])
        self.assertIn('multiple receipts',' '.join(self.s['timing_warnings']))

    def test_interior_missing_field_and_counter_gap_are_not_zero(self):
        for defect in ('missing','gap','reset'):
            with self.subTest(defect):
                self.s['timing_cache']={}
                rows=deepcopy(self.rows)
                middle=deepcopy(rows[3])
                middle.update(at=600)
                if defect=='missing':
                    del middle['worker_seconds']['publish']
                elif defect=='gap':
                    rows[3]['at']=399
                    middle['at']=1001
                    rows[4]['at']=1010
                    rows[-1]['at']=1020
                    self.s['done']['publication/II']=1008
                else:
                    middle['worker_seconds']['publish']-=1
                rows.insert(4,middle)
                state=dict(self.s,now=1020,timing_warnings=[],unpriced=[])
                p=barriers.closeout(state,rows)['publication/III']
                self.assertEqual([v['stage'] for v in p['observations']],['Final','I'])
                self.assertIn(defect,' '.join(state['timing_warnings']))
                self.s['done']['publication/II']=890

    def test_cold_start_is_not_a_fallback_after_basis_loss(self):
        self.rows=self.rows[-2:]
        after=self.closeout()
        for key in ('publication/III','review/package'):
            self.assertNotIn(key,after)
            self.assertIn(key,self.s['unpriced'])
        self.s.update(done={},timing_cache={})
        self.rows=[dict(at=1010,worker_seconds={})]
        new=self.closeout()['publication/Final']
        self.assertEqual(new['basis'],'cold start')
        self.assertFalse(self.s['unpriced'])

    def test_age_and_credit_follow_only_visible_samples(self):
        before=self.closeout()
        self.append(1011,publish=0)
        self.assertEqual(self.closeout(),before)
        self.assertNotIn('reset',' '.join(self.s['timing_warnings']))

    def test_flat_counter_and_possible_retry(self):
        self.append(1100,**{'report-end':1200})
        self.append(1300,**{'report-end':1200})
        self.s['now']=1430
        package='review/package'
        costs=self.s['barriers']=self.closeout()
        p=costs[package]
        self.assertEqual(p['elapsed'],1200)
        self.assertTrue(p['fresh_attempt'])
        self.assertIn('fresh attempt',' '.join(self.s['timing_warnings']))
        self.assertEqual(graph.residual(p,'high'),p['high'])
        self.assertLess(graph.residual(p),p['seconds'])
        slow={job.key:job for job in graph.build(self.s,(),1.18)}
        self.assertEqual(slow[package].seconds,p['high'])
        self.s['receipt_breaks']=[package]
        self.assertEqual(self.closeout()[package]['elapsed'],0)
        self.s['receipt_breaks']=[]
        self.append(1400,**{'report-end':1240})
        # Both statuses predate the observed withdrawal at 1430.
        self.assertEqual(self.closeout()[package]['elapsed'],0)

    def test_explicit_interruption_and_reset_remove_credit(self):
        for problem in ('blocked','health','reset'):
            with self.subTest(problem):
                self.rows=self.rows[:6]
                self.append(1100,**{'report-end':1200})
                self.append(1300,**{'report-end':1100 if problem=='reset' else 1220})
                if problem!='reset':
                    self.rows[-1][problem]=['review/package'] if problem=='blocked' else False
                self.s['now']=1430
                self.assertEqual(self.closeout()['review/package']['elapsed'],0)

    def test_size_uncertainty_widens_publication_and_package(self):
        base=dict(at=0,completed_tasks=0,worker_seconds=dict(publish=0))
        def prices(delta):
            rows=[base,dict(base,at=100,completed_tasks=delta,workload={
                'Final':dict(sealed=True,blocks=180),'I':dict(sealed=True,blocks=270)}),
                  dict(base,at=200,worker_seconds=dict(publish=300))]
            state=dict(self.s,done={'publication/Final':190},timing_cache={})
            return barriers.closeout(state,rows)
        point=prices(0)
        spread=prices(24)
        for key in ('publication/I','review/package'):
            self.assertLess(spread[key]['low'],point[key]['low'])
            self.assertGreater(spread[key]['high'],point[key]['high'])

    def test_wave_is_fast_only_counts_all_blocks_and_needs_evidence(self):
        s=self.s
        s['grant'].update(corrected=4,at=1010)
        s['blocks']['III']=6
        s['done']['seal/III']=800
        def row(at,confirm):
            return dict(at=at,worker_seconds=dict(confirm=confirm),grant=dict(corrected=4),
                        workload={'III':dict(blocks=6,sealed=True)})
        rows=[row(900,100),row(1000,300)]
        barriers.infer(s,rows)
        self.assertEqual(s['active_wave'],dict(stage='III',count=4,seconds=50))
        for factor in (.8,1.,1.18):
            jobs={j.key:j for j in graph.build(s,(),factor)}
            parts=[j for k,j in jobs.items() if k.startswith('panels/III')]
            self.assertEqual(sum(j.count for j in parts),6)
            self.assertEqual(len(parts),2 if factor<1 else 1)
            self.assertEqual(set(jobs['complete/III'].deps),{j.key for j in parts})
        for bad in (row(1000,100),row(1000,90),dict(rows[1],grant=dict(corrected=3)),
                    dict(rows[1],worker_seconds={}),dict(rows[1],workload={}),
                    dict(rows[1],at=1011),dict(rows[1],at=700)):
            barriers.infer(s,[rows[0],bad])
            self.assertNotIn('active_wave',s)

    def test_prior_marker_withdrawal_restores_job_but_no_elapsed_credit(self):
        before=self.closeout()
        key='publication/II'
        self.s['done'].pop(key)
        self.s['receipt_breaks']=[key]
        changed=self.closeout()
        self.assertEqual(changed[key]['elapsed'],0)
        self.assertEqual(changed[key]['seconds'],450)
        self.assertEqual(changed['review/package']['seconds'],before['review/package']['seconds'])
        self.s.update(receipt_breaks=[],now=1300)
        self.s['done'][key]=1200
        self.append(1250,publish=1900)
        replaced=self.closeout()
        self.assertEqual(replaced['review/package']['seconds'],before['review/package']['seconds'])
        self.assertTrue(replaced['review/package']['retained'])
        self.assertEqual(replaced['publication/III']['elapsed'],0)

    def test_first_provisional_receipt_keeps_successors_at_cold_start(self):
        s=self.s
        s.update(done={'complete/Final':1003},timing_cache={})
        self.rows=[dict(at=1000,worker_seconds={'complete':0})]
        result=barriers.infer(s,self.rows)
        self.assertNotIn('complete/Final',result)
        self.assertEqual(result['complete/I']['basis'],'cold start')
        self.assertEqual(result['complete/I']['elapsed'],0)
        self.assertFalse(s['unpriced'])

    def test_only_post_failure_service_can_count_towards_retry(self):
        self.append(1100,**{'report-end':1200})
        self.rows[-1]['blocked']=['review/package']
        self.append(1200,**{'report-end':1200})
        self.rows[-1]['blocked']=[]
        self.append(1300,**{'report-end':1280})
        self.s['now']=1320
        p=self.closeout()['review/package']
        self.assertEqual(p['elapsed'],100)
        self.assertEqual(graph.residual(p,'high'),p['high'])

    def test_reset_is_a_correction_and_attribution_reconciles(self):
        s=self.s
        s.update(slots=21,now=1100)
        self.append(1100,**{'report-end':80})
        s['barriers']=self.closeout()
        def finish():
            return s['now']+graph.run(graph.build(s,()),21)[0]['review/package']
        prior=dict(at=1100,controls={k:s[k] for k in forecast.CONTROLS},
                   barriers=s['barriers'],stages=[dict(eta=finish(),state='projected')])
        self.append(1200,**{'report-end':79})
        s['now']=1200
        s['barriers']=self.closeout()
        current=finish()
        delta=forecast.attribute(s,prior,current)
        self.assertAlmostEqual(delta['Workload progress'],0)
        self.assertAlmostEqual(delta['Attempt continuity correction'],80)
        self.assertAlmostEqual(sum(delta.values()),current-prior['stages'][0]['eta'])
