"""Reporting only. Synthetic traces cover legacy and current observer formats."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from . import accuracy, capacity, diagnostic, follow, forecast, graph, observe
from .test_isolation import fixture


def archived_signal(beat=892,issued=896):
    return dict(at=issued-1,issued_at=issued,model_version='eta-v3.1',
                capacity=dict(heartbeat=beat,current=0,epoch='matched',issue=None),
                warnings=['Panel status · '+capacity.PRIVATE_DONE])


def sample(**fields):
    value=dict(at=895,private_at=892,phase='panel',workers=0,issue=None,
               version=capacity.VERSION,start=610,verified_at=750,panel=36240)
    return dict(value,**fields)


class PrivateProgress(unittest.TestCase):
    def test_dispatcher_precedes_dashboard_and_verification(self):
        for count in (36240,None):
            p=dict(refresh=610,verified_at=750,count=count,concurrent=True,drain=None,cohorts=0)
            state=dict(now=896,after=p)
            capacity.prepare(state,[sample(panel=count)],{})
            self.assertEqual(state['capacity']['direct'],count)
            self.assertEqual(p['count'],count)
            self.assertEqual(state['capacity']['estimated_count'],36288)
            self.assertEqual(p['estimated_count'],36288)
            self.assertEqual(p['scored_at'],892)
            self.assertIsNone(state['capacity']['first_full_page_at'])
            self.assertFalse(diagnostic.verified(p))

    def test_legacy_dispatcher_saturates_estimate_even_with_full_exposure(self):
        readings=[sample(private_at=None,workers=3,at=t,epoch='a',version='eta-v3.1')
                  for t in range(600,901,60)]
        p=dict(refresh=610,verified_at=750,count=36240,concurrent=True,drain=None,cohorts=0)
        state=dict(now=900,after=p)
        capacity.prepare(state,readings,{},[archived_signal()])
        self.assertEqual(state['capacity']['direct'],36240)
        self.assertEqual(state['capacity']['estimated_count'],36288)
        self.assertFalse(diagnostic.verified(p))

    def test_accuracy_uses_confirmed_progress_at_and_after_heartbeat(self):
        windows=[(610,750,36240),(1200,1340,36288)]
        for target in (892,900):
            self.assertEqual(accuracy._counts(windows,target,'panel',892),(36288,)*3)
        self.assertEqual(accuracy._counts(windows,891,'panel',892),
                         accuracy._counts(windows,891,'panel'))
        self.assertIsNone(accuracy._counts([],900,'diagnostic',892))

    def test_mature_forecast_corrected_without_rewriting_either_record(self):
        issue=dict(at=0,issued_at=1,model_version='eta-v3.1',projected={'panel':{'15':36288}})
        rows=[issue,archived_signal()]
        pages=[sample(private_at=None),sample(at=1400,start=1200,verified_at=1340,
                                             private_at=None,panel=36288)]
        snapshot=deepcopy((rows,pages))
        def score(history,samples,now=1400):
            return accuracy.concurrent(history,samples,now)['eta-v3.1']['panel']['15']
        self.assertEqual(score(rows,pages,900)['n'],0)
        self.assertGreater(score([issue],pages)['mae'],0)
        self.assertEqual(score(rows,pages)['mae'],0)
        self.assertEqual(score(rows,pages)['n_interval'],0)
        self.assertEqual(score([issue],[sample()],901)['mae'],0)
        self.assertEqual((rows,pages),snapshot)

    def test_archived_private_signal_survives_sample_expiry(self):
        record=dict(at=900,issued_at=901,model_version='eta-v3.1.1',
                    capacity=dict(private_seen_at=892))
        self.assertIsNone(capacity.private_completion([], [record],900))
        self.assertEqual(capacity.private_completion([], [record],901),892)
        page_only=dict(record,capacity=dict(first_full_page_at=892),
                       telemetry=dict(private_scored_at=891))
        self.assertIsNone(capacity.private_completion([], [page_only],901))

    def test_only_timely_positive_observations_qualify(self):
        for evidence in (sample(at=980),sample(private_at=896),sample(issue='transition'),
                         sample(private_at=None),sample(phase='diagnostic'),sample(workers=2)):
            self.assertIsNone(capacity.private_completion([evidence],[],910))
        self.assertIsNone(capacity.private_completion([],[archived_signal(issued=920)],910))
        self.assertIsNone(capacity.private_completion([],[dict(archived_signal(),warnings=[])],910))


class Attribution(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root=Path(d.name)
        now=follow.cut(29,16)
        fixture(root,now)
        self.s,_=observe.read_inputs(root,{},now)
        self.s.update(route=(),slots=21,blocks=dict.fromkeys(graph.STUDIES,0))
        self.s['blocks']['III']=42

    def issue(self):
        s=self.s
        eta=s['now']+graph.run(graph.build(s,()),21)[0]['review/package']
        return deepcopy(dict(at=s['now'],controls={k:s[k] for k in forecast.CONTROLS},
                             stages=[dict(state='projected',eta=eta)],barriers=s.get('barriers',{})))

    def compare(self,prior):
        finish=self.issue()['stages'][0]['eta']
        changes=forecast.attribute(self.s,prior,finish)
        self.assertAlmostEqual(sum(changes.values()),finish-prior['stages'][0]['eta'])
        return changes

    def test_legacy_price_swap_is_separate_from_progress(self):
        prior=self.issue()
        prior.pop('barriers')
        self.s['now']+=300
        self.s['barriers']={'complete/III':dict(seconds=1420,elapsed=0)}
        changes=self.compare(prior)
        self.assertAlmostEqual(changes['Revised sealing and verification durations'],1180)
        self.assertAlmostEqual(changes['Workload progress'],0)
        self.assertEqual(changes['Elapsed time'],300)

    def test_active_time_and_finished_blocks_are_progress(self):
        self.s['barriers']={'complete/III':dict(seconds=1400,elapsed=0)}
        prior=self.issue()
        self.s['now']+=100
        self.s['blocks']['III']=21
        self.s['barriers']['complete/III']['elapsed']=50
        changes=self.compare(prior)
        self.assertAlmostEqual(changes['Workload progress'],-graph.TIMES['confirm']-50)
        self.assertNotIn('Revised sealing and verification durations',changes)
        self.assertNotIn('Screening and rosters',changes)
        self.s['barriers']['complete/III']['seconds']=1450
        self.assertAlmostEqual(self.compare(prior)['Revised sealing and verification durations'],50)

    def test_reconcile_historical_transition_only_when_tail_matches(self):
        def record(t,n,rate,duration,version):
            finish=t+((n+20)//21)*rate+duration
            return dict(at=t,model_version=version,controls=dict(slots=21,blocks={'III':n},
                        times={'confirm':rate}),stages=[dict(name=follow.PACKAGE,eta=finish+885),
                        dict(name='Critic III',eta=finish)])
        a=record(0,504,189,240,'eta-v3.1')
        b=record(300,463,190,1420,'eta-v3.1.1')
        b['barriers']={'complete/III':dict(seconds=1420,elapsed=0)}
        result=forecast.timing_revision([a,b])
        self.assertEqual(result['net'],b['stages'][0]['eta']-a['stages'][0]['eta'])
        self.assertEqual(result['changes']['Revised verification duration'],1180)
        self.assertEqual(result['changes']['Completed confirmation work'],-189)
        b['stages'][0]['eta']+=1
        self.assertIsNone(forecast.timing_revision([a,b]))
