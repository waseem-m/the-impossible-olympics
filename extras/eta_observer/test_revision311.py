"""Only synthetic operational snapshots. No simulator, DB or model access."""
import tempfile
from pathlib import Path
import unittest

from . import accuracy, barriers, capacity, diagnostic, follow, forecast, graph, observe, parallel
from .test_isolation import fixture, write


class Timing(unittest.TestCase):
    def setUp(self):
        self.now=t=follow.cut(29,16)
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.c,_,self.a=fixture(self.root,t)
        self.s,self.rows=observe.read_inputs(self.root,{},t)
        self.s['route']=()

    def test_serial_costs_from_counter_differences_and_full_roster(self):
        s=self.s
        def row(t,seal,check):
            work={k:dict(sealed=t>=q,blocks=(n if t==q else 0))
                  for k,q,n in [('Final',200,150),('I',600,240),('II',1000,300)]}
            return dict(at=t,grant={'corrected':1},completed_tasks=t//100,workload=work,
                        worker_seconds={'seal':seal,'complete':check})
        rows=[row(100,0,0),row(200,100,0),row(300,100,400),
              row(500,100,400),row(600,260,400),row(700,260,1000),
              row(900,260,1000),row(1000,594,1000),row(1100,594,2270),
              row(1200,694,2270),row(1300,810,2270)]
        s.update(now=1210,done={k+'/'+stage:t+off for k,off in [('seal',0),('complete',100)]
                  for stage,t in [('Final',200),('I',600),('II',1000)]})
        costs=s['barriers']=barriers.infer(s,rows)
        self.assertEqual(costs['seal/III']['elapsed'],110)
        self.assertEqual(costs['complete/III']['elapsed'],0)
        self.assertEqual(costs['seal/III']['observations'][-1]['seconds'],334)
        self.assertEqual(costs['complete/III']['observations'][-1]['seconds'],1270)
        self.assertEqual(costs['complete/III']['observations'][-1]['actors'],100)
        jobs={j.key:j for j in graph.build(s,())}
        self.assertAlmostEqual(jobs['seal/III'].seconds,costs['seal/III']['seconds']-110)
        self.assertGreater(jobs['complete/III'].seconds,1200)
        costs['seal/III']['elapsed']=5000
        self.assertGreater(next(j.seconds for j in graph.build(s,()) if j.key=='seal/III'),0)
        s['done']['seal/III']=1250
        self.assertNotIn('seal/III',barriers.infer(s,rows))

    def test_live_verification_does_not_reprice_on_remaining_blocks(self):
        s=self.s
        def series(remaining):
            return [dict(at=t,worker_seconds={'complete':sec},completed_tasks=i,grant={'corrected':1},
                         workload={'Final':dict(sealed=t>=200,blocks=remaining if t>200 else 150)})
                    for i,(t,sec) in enumerate([(100,0),(200,0),(300,180)])]
        s['now']=320
        early=barriers.infer(s,series(30))['complete/Final']
        late=barriers.infer(s,series(0))['complete/Final']
        self.assertEqual(early,late)
        self.assertEqual(late['elapsed'],200)
        s['grant']['corrected']=0
        self.assertEqual(barriers.infer(s,series(0))['complete/Final']['elapsed'],180)
        bad=series(0)
        bad[1]['worker_seconds']['complete']=200
        self.assertNotIn('complete/Final',barriers.infer(s,bad))

    def test_rates_obey_the_remaining_physical_budget(self):
        s=self.s
        for left in (1800,0):
            s['snap']['decisions']=s['snap']['total']-left
            rows=[dict(s['snap'],at=self.now-1800,decisions=s['snap']['decisions']-18_000_000),s['snap']]
            result=forecast.report(s,rows,[],{'chosen':'previous'})
            self.assertEqual(result['rate'],10000)
            for col in ('short_30m','graph_30m','prediction'):
                self.assertLessEqual(result[col]*1800,left)
            self.assertLessEqual(result['training_15m']*900,left)

    def test_nominal_panel_cost_is_not_the_slow_case(self):
        p=dict(panel_fit=dict(unit=20,low=10,high=29,cohort_costs={'1':dict(unit=16,high=33)}))
        self.assertEqual(parallel.service(p,0,1),20)
        self.assertEqual(parallel.service(p,1,1),16)
        self.assertEqual(parallel.service(p,0,.75),10)
        self.assertEqual(parallel.service(p,1,1.65),33)

    def test_diagnostic_takes_its_own_limit_including_zero(self):
        t=self.now
        write(self.a/'execution-v2/panel-drained.json',{'at':t-5})
        write(self.c/'grant.json',dict(at=t,epoch='ok',pid=12,supplementary=2))
        write(self.a/'execution-v2/status.json',dict(at=t,epoch='ok',owner=[12],active=0,residual=0))
        for slots in (8,3,0):
            write(self.a/'final-endpoint-diagnostic-v1/status.json',
                  dict(at=t,stage='score-0',done=2,active=2,slots=slots))
            m=capacity.sample(self.root,lambda:t)
            self.assertEqual((m['workers'],m['residual'],m['phase']),(2,slots,'diagnostic'))

    def test_private_dispatcher_before_publication_and_history_migration(self):
        t=self.now
        write(self.a/'execution-v2/retired.json',dict(mode='retired-residual-v1'))
        write(self.a/'execution-v2/transferred',{})
        write(self.c/'grant.json',dict(at=t,epoch='a',pid=1,supplementary=0))
        write(self.a/'execution-v2/status.json',dict(at=t-2,epoch='a',owner=[1],active=0,
                                                        reason=capacity.PRIVATE_DONE))
        reading=capacity.sample(self.root,lambda:t)
        self.assertEqual(reading['private_at'],t-2)
        p=self.s['after']
        p.update(count=36240,refresh=t-160,verified_at=t-100)
        reading.update(panel=p['count'],start=t-160,verified_at=t-100)
        capacity.prepare(self.s,[reading],{})
        self.assertEqual(p['scored_at'],t-2)
        self.assertEqual(p['count'],36240)
        self.assertFalse(diagnostic.verified(p))
        prior=dict(at=t-30,issued_at=t-29,model_version='eta-v3.1',
                   warnings=['Panel status · '+capacity.PRIVATE_DONE],
                   capacity=dict(epoch='a',current=0,heartbeat=t-31))
        capacity.prepare(self.s,[reading],{},[dict(prior,issued_at=t+1)])
        self.assertEqual(p['scored_at'],t-2)
        capacity.prepare(self.s,[reading],{},[prior])
        self.assertEqual(p['scored_at'],t-31)

    def test_review_exit_consumes_gate_once_but_preserves_actual_holds(self):
        t=self.now
        p=self.s['after']
        p.update(count=36288,cohorts=0,refresh=t-1300,drain=t-100,restore=t-90,reason='Scoring drained',
                 review_verified=True,review_at=t-70,reports=[t-60]*3+[0],
                 endpoint=dict(stage='score-3',at=t,done=527,slots=1),diagnostic_unit=10)
        def score():
            return follow.evidence(self.s,[t]*3,[])[0][-2]['eta']
        self.assertEqual(score(),t+10)
        p['endpoint']['reason']='Dashboard refreshing'
        self.assertGreater(score(),t+10)
        p['withdrawn']=True
        self.assertIsNone(score())
        p.update(withdrawn=False,review_at=t-105)
        self.assertIsNone(score())


class Issuance(unittest.TestCase):
    def test_issued_window_and_publication_delays(self):
        row=dict(at=20,asof=0,issued_at=100,model_version='v',decisions=0,total=99999,
                 prediction=10,training_15m=10,projected={'workers':{'15':5},'panel':{'15':80}})
        truth=[dict(at=t,decisions=max(0,t-100)*10) for t in range(0,2001,200)]
        samples=[dict(at=t,workers=5,start=t,verified_at=t,panel=80 if t>=1000 else 16)
                 for t in range(100,1001,60)]
        def score(now):
            return accuracy.concurrent([row],samples,now,truth)['v']
        for key in ('training','workers','panel'):
            self.assertEqual(score(999)[key]['15']['n'],0)
            self.assertEqual(score(1000)[key]['15']['n'],1)
        self.assertAlmostEqual(score(1000)['workers']['15']['mae'],0)
        self.assertEqual(score(1000)['panel']['15']['mae'],0)
        self.assertEqual(accuracy._prospective(truth[:-1],[row])[0]['issued']['n'],0)
        truth.insert(1,dict(at=100,decisions=0))
        self.assertEqual(score(1000)['training']['15']['mae'],0)
        self.assertEqual(accuracy._prospective(truth,[row])[0]['issued']['mae'],0)

    def test_private_accuracy_uses_first_dispatcher_signal_without_mutating_history(self):
        def point(t,eta):
            return dict(at=t,issued_at=t+1,asof=t,model_version='eta-v3.1',
                        stages=[dict(name='Panel scoring',state='conditional',eta=eta,low=eta-4,high=eta+4)])
        signal=point(120,200)
        signal.update(capacity=dict(current=0,heartbeat=119,epoch='valid'),
                      warnings=['Panel status · '+capacity.PRIVATE_DONE])
        page=point(300,300)
        page['stages'][0].update(state='complete',actual=300)
        rows=[point(10,118),signal,page]
        self.assertEqual(accuracy._milestones(rows)['Panel scoring']['first_complete'],119)
        m=accuracy.concurrent(rows,[],350)['eta-v3.1']['milestones']['Panel scoring']
        self.assertEqual(m['n'],1)
        self.assertAlmostEqual(m['mae_minutes'],1/60)
        self.assertEqual(signal['stages'][0]['state'],'conditional')

    def test_no_trivial_score_after_training_completed(self):
        row=dict(at=0,asof=0,decisions=10,total=10,issued_at=0,prediction=0)
        truth=[dict(at=t,decisions=10) for t in (0,1800)]
        self.assertEqual(accuracy._prospective(truth,[row])[0]['issued']['n'],0)

    def test_pause_in_status_sampling_excludes_issue_from_training_scores(self):
        row=dict(at=30,issued_at=90,asof=0,decisions=0,total=20000,training_15m=10)
        truth=[dict(at=t,decisions=t*10) for t in (0,700,990)]
        self.assertIsNone(accuracy._issued_rate(truth,row,900))
