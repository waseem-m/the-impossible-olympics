"""Disposable occupancy, 15-minute horizon and reservation examples."""
import unittest

from . import graph


SAMPLES = [('III-256',n,1800-35*n,90) for n in (6,8,18,20)]


def fit(key='fit/x', count=1, sec=1200, rate=1000, kind='III-256', deps=()):
    return graph.Job(key,6,sec,deps,count,'Recent training',rate*sec,kind)


def job(key, sec, count=1, deps=()):
    return graph.Job(key,13,sec,deps,count,'Measured evaluation')


class Occupancy(unittest.TestCase):
    def test_headroom_then_measurements_and_seal(self):
        jobs = [fit(count=6), fit('fit/y',count=6,deps=('fit/x',)),
                job('measure/x',120,6,('fit/x',)),
                job('seal/III',30,deps=('fit/y','measure/x')),
                job('panels/III',60,25,('seal/III',)),
                job('review/package',20,deps=('panels/III',))]
        old,cost = graph.run(jobs,21)
        end,newcost = graph.run(jobs,21,profile=True)
        self.assertEqual(old,{k:end[k] for k in old})
        self.assertEqual(newcost,cost)
        self.assertEqual([(round(a,4),round(b,4),n) for a,b,n in end['profile']],[
            (0,872.32,15),(872.32,1320,9),
            (1320,2072.32,15),(2072.32,2400,9),
            (2400,2490,0),(2490,2550,17),(2550,2570,0)])

    def test_saturated_tail_and_external_occupancy(self):
        jobs=[fit(count=21,sec=20)]
        end,_=graph.run(jobs,21,profile=True)
        self.assertEqual(end['profile'],[(0,20,0)])
        end,_=graph.run([fit()],20,profile=True)
        self.assertEqual(end['profile'],[(0,1200,0)])
        with self.assertRaises(ValueError):
            graph.run(jobs,0,profile=True)

    def test_training_horizons_include_partial_jobs(self):
        jobs=[fit(count=6),job('measure/r',200,deps=('fit/x',)),
              fit('fit/late',deps=('measure/r',),rate=500)]
        end,_=graph.run(jobs,21,profile=True)
        self.assertAlmostEqual(end['train_15'],6000)
        self.assertAlmostEqual(end['short_rate']*1800,7200000+400*500)
        self.assertEqual(graph.run([job('seal/III',90)],21,profile=True)[0]['train_15'],0)

    def test_occupancy_load_and_worker_retirement(self):
        jobs=[fit(count=6,sec=3000)]
        def model(plan):
            return graph.run(jobs,21,profile=True,
                occupancy=dict(samples=SAMPLES,background=plan))
        effects=graph.load_effects(SAMPLES)['III-256']
        busy,worker_cost=model([(0,900,15)])
        quiet,_=model([])
        self.assertAlmostEqual(busy['train_15'],6000*effects[21])
        self.assertGreater(quiet['train_15'],busy['train_15'])
        self.assertAlmostEqual(busy['short_rate'],3000*(effects[21]+effects[6]))
        self.assertAlmostEqual(busy['training'],900+(3000-900*effects[21])/effects[6])
        self.assertAlmostEqual(worker_cost['Recent training'],busy['training']*6)
        deferred,_=model([(900,1800,15)])
        self.assertAlmostEqual(deferred['train_15'],quiet['train_15'])
        self.assertAlmostEqual(deferred['short_rate'],busy['short_rate'])

    def test_skip_weak_or_unrelated_load_evidence(self):
        self.assertEqual(graph.load_effects(SAMPLES[:3]),{})
        self.assertEqual(graph.load_effects([SAMPLES[0]]*8),{})
        effects=graph.load_effects(SAMPLES)['III-256']
        self.assertAlmostEqual(effects[13],1.)
        self.assertEqual(effects[6],effects[1])
        self.assertEqual(effects[21],effects[20])
        queue=[fit(kind='II-128'),graph.Job('fit/old',6,1200,(),1,'Historical training',1200000,'III-256')]
        end,_=graph.run(queue,21,profile=True,occupancy=dict(samples=SAMPLES))
        self.assertEqual(end['training'],1200)
        self.assertAlmostEqual(end['train_15'],2000)

    def test_concurrent_measurements_change_matching_training_speed(self):
        # All 21 slots busy at first. Only the six fits remain after measurement.
        jobs=[fit(count=6,sec=3000),job('measure/r',450,15)]
        end,_=graph.run(jobs,21,profile=True,occupancy=dict(samples=SAMPLES))
        effects=graph.load_effects(SAMPLES)['III-256']
        self.assertAlmostEqual(end['train_15'],3000*(effects[21]+effects[6]))
        self.assertEqual(end['profile'][0],(0,450,0))
