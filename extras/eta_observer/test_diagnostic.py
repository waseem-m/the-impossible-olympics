"""All times are disposable observations. Nothing here can issue a lease."""
import unittest

from . import diagnostic as d
from .follow import PANEL, DIAG, cut


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.t = t = cut(29,15)
        self.p = dict(drain=t-360, restore=t-330, reason='Scoring drained',
                      refresh=t-300, verified_at=t-210, published_at=t-190,
                      dashboard_seconds=90, cohorts=12, count=36288, reports=[0]*4,
                      reserve=900, endpoint={}, withdrawn=False, veto=False)

    def estimate(self, capacity=21, factor=1, **updates):
        p = dict(self.p,**updates)
        return d.project(p,self.t,p['drain'],capacity,factor)

    def test_start_before_drain_and_missed_cycle(self):
        t = self.t
        self.p.update(drain=t-250,restore=t-230)
        self.assertFalse(d.verified(self.p))
        # Publication is later than drainage but this generation started too soon.
        self.assertEqual(self.estimate()[PANEL],t+390)
        self.assertEqual(self.estimate(missed_refreshes=1)[PANEL],t+990)
        self.assertEqual(self.estimate(cohorts=11)[PANEL],t+390)
        self.p['refresh'] = self.p['drain']
        self.assertTrue(d.verified(self.p))
        self.assertEqual(self.estimate()[PANEL],t-190)
        self.assertFalse(d.verified(dict(self.p,verified_at=t-180)))

    def test_drained_restoration_only(self):
        for wrong in (dict(reason='Manual restoration'),dict(restore_valid=False),
                      dict(restore=self.t-400),dict(restore=cut(30,17,30))):
            row = self.estimate(**wrong)
            self.assertIsNone(row[d.ARENA])
            self.assertIsNone(row[DIAG])
            self.assertEqual(row[PANEL],self.t-190)
        self.assertEqual(self.estimate(restore=None)[d.ARENA],self.t+60)
        self.assertIsNotNone(self.estimate(restore=None)[DIAG])

    def test_veto_and_retired_capacity(self):
        for blocked in (dict(arena_busy=True),dict(veto=True),dict(withdrawn=True),
                        dict(endpoint=dict(reason='Arena requests have priority'))):
            self.assertIsNone(self.estimate(**blocked)[DIAG])
        self.assertIsNone(self.estimate(8)[DIAG])
        self.assertEqual(self.estimate(21)[DIAG], self.estimate(16)[DIAG])
        self.assertGreater(self.estimate(9)[DIAG], self.estimate(21)[DIAG])

    def test_exact_trial_budget_and_lost_exit(self):
        self.assertEqual(d._remaining(0), [1,131,132,132,132])
        for done in range(529):
            self.assertEqual(sum(d._remaining(done)),528-done)
        self.p.update(diagnostic_unit=2,refresh=self.t-2,verified_at=self.t-1,published_at=self.t)
        new = self.estimate(endpoint=dict(stage='trial',done=0))
        readback = self.estimate(endpoint=dict(stage='trial',done=1))
        authorized = self.estimate(endpoint=dict(stage='score-0',done=1))
        self.assertEqual(new[d.SCORE]-readback[d.SCORE],2)
        self.assertEqual(readback[d.SCORE]-authorized[d.SCORE],35)
        self.assertEqual(new['projected']['60'],8448)
        self.assertLessEqual(new['projected']['15'],new['projected']['30'])

    def test_last_group_and_recovered_partial_progress(self):
        t=self.t
        self.p.update(reports=[t-3,t-2,t-1,0],diagnostic_unit=10)
        tail=self.estimate(endpoint=dict(stage='score-3',done=527))
        self.assertEqual(tail[d.SCORE],t+10)
        self.assertEqual(tail[DIAG],t+85)
        self.assertAlmostEqual(tail['diagnostic_workers']['15'],85/900)
        restart=self.estimate(endpoint=dict(stage='waiting',done=None),last_known_batches=527)
        self.assertEqual(tail,restart)
        report=self.estimate(endpoint=dict(stage='report-3',done=528),diagnostic_scored_at=t-1)
        self.assertEqual(report[d.SCORE],t-1)
        self.assertEqual(report[DIAG],t+75)
        self.p['reports'][-1]=t
        self.assertEqual(self.estimate(endpoint=dict(stage='complete',done=528))[DIAG],t)

    def test_calendar_recurs_within_groups_and_freeze_overlap(self):
        t=cut(29,17)
        windows=list(d._cycles(dict(refresh=t,dashboard_seconds=90),t,t+4200,1))
        self.assertEqual([a-t for a,_ in windows[:6]], [600,900,1500,1800,2400,2700])
        self.assertEqual(d._advance(t,2000,windows),t+2360)
        self.assertEqual(d._advance(t+590,60,windows,restart=True),t+750)
        blocks=sorted(windows+[(cut(29,17,45),cut(29,18,1))])
        # A freeze and a refresh overlap. Only the union consumes time.
        self.assertEqual(d._advance(cut(29,17,44),120,blocks),cut(29,18,2)+30)
        self.assertGreater(self.estimate(dashboard_seconds=150)[DIAG],
                           self.estimate(dashboard_seconds=30)[DIAG])

    def test_no_new_grant_during_refresh(self):
        clocks=self.estimate(endpoint=dict(stage='waiting',reason='Dashboard refreshing'))
        self.assertGreater(clocks[DIAG],self.estimate()[DIAG])
        self.assertEqual(clocks[PANEL],self.p['published_at'])
