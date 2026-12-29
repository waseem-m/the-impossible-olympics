"""Counterfactual replay on one synthetic three-worker training point."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import accuracy, follow, forecast, graph, observe
from .test_graph31 import SAMPLES
from .test_isolation import fixture


RECONCILE = 'Occupancy and dependency reconciliation'


def finish(row):
    return row['stages'][0]['eta']


class OccupancyReplay(unittest.TestCase):
    def setUp(self):
        now = follow.cut(29, 16)
        with TemporaryDirectory() as tmp:
            fixture(Path(tmp), now)
            self.s, self.rows = observe.read_inputs(Path(tmp), {}, now)
        s = self.s
        s.update(occupancy_samples=SAMPLES, rates={'III-256':1000}, route=(), prior={},
                 blocks=dict.fromkeys(graph.STUDIES, 0), access_left=[], tier=0,
                 native={'earlier':[], 'legacy-finals':[]}, events={}, screen=0, gap=0, validation=0)
        s['after'].update(count=0, panel_unit=15, observed_active=15, concurrent=True)
        grid = patch.object(graph, 'grid', return_value=[('III', 'n', 256, (graph.FIRST[0],))])
        grid.start()
        self.addCleanup(grid.stop)
        s['done'] = {j.key:now-1 for j in graph.build(s, ())
                     if j.key != 'review/package' and not j.key.startswith(('fit/', 'measure/', 'curve/'))}

    def issue(self, previous=None):
        history = [previous] if previous else []
        row = forecast.report(self.s, self.rows, history, accuracy.backtest(self.rows, history))
        if previous:
            self.assertAlmostEqual(sum(row['attribution'].values()), finish(row)-finish(previous))
        return json.loads(json.dumps(row, allow_nan=False))

    def test_unchanged_replay_with_and_without_optional_scoring(self):
        nominal = self.s['now'] + graph.run(graph.build(self.s, ()), 21)[0]['review/package']
        for concurrent in (False, True):
            with self.subTest(concurrent=concurrent):
                self.s['after']['concurrent'] = concurrent
                prior = self.issue()
                if concurrent:
                    self.assertGreater(finish(prior), nominal)
                else:
                    self.assertLess(finish(prior), nominal)
                expected = {'Elapsed time':0, 'Workload progress':0}
                self.assertEqual(self.issue(prior)['attribution'], expected)
                del prior['controls']['occupancy']  # legacy issue
                self.assertEqual(self.issue(prior)['attribution'], expected)

    def test_each_swap_uses_its_own_residual_profile(self):
        prior = self.issue()
        self.s['rates']['III-256'] = 850
        repriced = self.issue()
        self.s['grant'].update(visual=1, corrected=20)
        self.s['now'] += 60
        current = self.issue(prior)
        delta = current['attribution']
        self.assertEqual(delta['Elapsed time'], 60)
        self.assertEqual(delta['Workload progress'], 0)
        self.assertAlmostEqual(delta['Training rates'], finish(repriced)-finish(prior))
        self.assertAlmostEqual(delta['Worker availability'], finish(current)-60-finish(repriced))
        self.assertNotIn(RECONCILE, delta)

    def test_progress_changes_optional_headroom(self):
        prior = self.issue()
        for seed in graph.SEEDS:
            self.s['ages'][f'n/{seed}'] = 100000
        delta = self.issue(prior)['attribution']
        self.assertLess(delta['Workload progress'], 0)
        self.assertNotIn(RECONCILE, delta)

    def test_lost_and_newly_supported_load_effects_are_not_progress(self):
        fitted = self.issue()
        self.s['occupancy_samples'] = SAMPLES[:3]
        weak = self.issue(fitted)
        self.s['occupancy_samples'] = SAMPLES
        restored = self.issue(weak)
        for row in (weak, restored):
            self.assertEqual(row['attribution']['Workload progress'], 0)
            self.assertNotEqual(row['attribution'][RECONCILE], 0)
        self.assertEqual(finish(restored), finish(fitted))

    def test_changed_optional_cutoff_is_not_progress(self):
        self.s['after']['endpoint']['deadline'] = self.s['now'] + 30
        prior = self.issue()
        self.s['now'] += 40
        delta = self.issue(prior)['attribution']
        self.assertEqual(delta['Elapsed time'], 40)
        self.assertEqual(delta['Workload progress'], 0)
        self.assertLess(delta[RECONCILE], 0)

    def test_rejected_optional_evidence_is_not_progress(self):
        prior = self.issue()
        self.s['after']['sample_issue'] = 'invalid'
        delta = self.issue(prior)['attribution']
        self.assertEqual(delta['Workload progress'], 0)
        self.assertLess(delta[RECONCILE], 0)
