"""Dispatcher exceptions may leave every report marker and counter unchanged."""
from copy import deepcopy
import unittest

from . import test_diag32


class Integrity321(unittest.TestCase):
    def fixture(self):
        # Use the same live-cache path and full, unchanged proof as Revision 3.2.
        case=test_diag32.ProofHistory()
        case.setUp()
        return case

    def test_rejection_after_completion_preserves_only_historical_proof(self):
        for reason in ('Invalid packet link','Invalid panel clearance','Unverified package',
                       'Release revoked','Different release build','Permission mismatch',
                       'Missing or stale diagnostic compatibility proof','Unsafe diagnostic storage',
                       'New dispatcher failure'):
            with self.subTest(reason=reason):
                case=self.fixture()
                case.tick(stage='report-3',reason='report-3',at=case.t-2)
                case.tick()
                proof=deepcopy(case.cache['diagnostic_ack'])
                for status in (dict(reason=reason),dict(stage='waiting',done=None,registration=None,
                                                        reason='Waiting for post-panel checks'),{}):
                    report=case.tick(at=case.t,**status)
                    self.assertEqual(case.cache['diagnostic_ack'],dict(proof,dispute=reason))
                    self.assertFalse(any(case.p['acknowledged']))
                    self.assertNotIn('diagnostic_scored_at',case.p)
                    self.assertNotIn('diagnostic',case.projected)
                    self.assertIn('4 / 4 previously acknowledged',report['note'])
                    self.assertNotIn('complete',case.rows[-2]['note'])
                    for row,stamp in zip(case.rows[-2:],(case.t-2,case.t-1)):
                        self.assertEqual(row['state'],'disputed')
                        self.assertEqual(row['historical_at'],stamp)
                        self.assertIn(reason,row['note'])
                        self.assertTrue(all(row[k] is None for k in ('eta','low','high')))

    def test_late_read_of_rejection_after_last_accepted_heartbeat(self):
        case=self.fixture()
        case.tick()
        accepted=case.t-1
        case.t+=500
        row=case.tick(reason='Release revoked',at=accepted+1)
        self.assertEqual(row['state'],'disputed')
        self.assertEqual(row['historical_at'],accepted)
        self.assertFalse(any(case.p['acknowledged']))

    def test_legacy_acknowledgment_bounds_scoring_during_migration(self):
        from . import app, diagnostic, follow
        for mismatch in ('', 'drain', 'last', 'future', 'early', 'version', 'registration'):
            with self.subTest(mismatch=mismatch):
                case=self.fixture()
                case.tick()
                old=case.cache['diagnostic_ack']
                for key in ('identity','ids','at','scored_at'):
                    old.pop(key)
                p=deepcopy(case.base)
                last=old['accepted'][-1]
                score=last-10
                times={'Panel drainage':p['drain']+int(mismatch=='drain'),
                       diagnostic.ARENA:p['restore'],follow.DIAG:last-int(mismatch=='last'),
                       diagnostic.SCORE:p['restore']-10 if mismatch=='early' else score}
                prior=dict(model_version='eta-v3.1.3' if mismatch!='version' else 'eta-v1',
                           issued_at=case.t+int(mismatch=='future')*1000,
                           telemetry=dict(diagnostic_batches=528),
                           stages=[dict(name=k,actual=v,state='complete') for k,v in times.items()])
                p['endpoint'].update(at=case.t+59)
                if mismatch=='registration':
                    p['endpoint']['registration']='different'
                app.update_panel(dict(after=p,now=case.t+60),case.cache,[prior])
                if mismatch=='registration':
                    self.assertTrue(p.get('diagnostic_dispute'))
                    self.assertNotIn('diagnostic_scored_at',p)
                else:
                    self.assertEqual(p['diagnostic_scored_at'],last if mismatch else score)
                    self.assertEqual(p['acknowledged'][-1],last)

    def test_rejection_during_restart_cannot_promote_an_unverified_marker(self):
        for reason in ('Invalid packet link','Unverified package','Release revoked'):
            with self.subTest(reason=reason):
                case=self.fixture()
                case.tick(stage='report-3',reason='report-3')
                case.tick(stage='waiting',done=None,registration=None,reason=reason)
                row=case.tick(at=case.t)
                self.assertEqual(row['state'],'disputed')
                self.assertIn('3 / 4 previously acknowledged',row['note'])
                self.assertNotIn('historical_at',row)
                self.assertEqual(case.rows[-2]['historical_at'],case.t-1)

    def test_recoverable_holds_cannot_promote_or_invalidate_a_prefix(self):
        case=self.fixture()
        case.tick(stage='report-3',reason='report-3')
        for reason in ('Dashboard refreshing','database is locked','database table is locked',
                       'Release gates unavailable','Arena requests have priority','Scoring held',
                       'Resource pressure','Storage protection','Unreconciled physical occupancy',
                       'Dispatcher change or hold','Inconsistent physical accounting',
                       'Rollback, withdrawal, protected work or time reserve'):
            with self.subTest(reason=reason):
                row=case.tick(reason=reason)
                self.assertEqual(row['state'],'blocked')
                self.assertIn('3 / 4',row['note'])
                self.assertEqual(case.rows[-2]['state'],'complete')
        self.assertEqual(case.tick(at=case.t)['state'],'complete')

    def test_restart_and_brief_contention_preserve_completed_proof(self):
        case=self.fixture()
        initial=case.tick()
        for status in (dict(stage='waiting',done=None,registration=None,
                            reason='Waiting for post-panel checks'),
                       dict(reason='database is busy'),dict(reason='Dashboard refreshing')):
            with self.subTest(status=status):
                row=case.tick(at=case.t,**status)
                self.assertEqual((row['state'],row['eta']),('complete',initial['eta']))

    def test_unknown_error_before_any_proof_blocks_only_this_reading(self):
        case=self.fixture()
        case.tick(stage='review',reason='review',done=0)
        self.assertEqual(case.tick(reason='Unknown error')['state'],'blocked')
        self.assertEqual(case.tick(at=case.t)['state'],'complete')

    def test_failure_before_observation_does_not_gain_a_proof_on_restart(self):
        case=self.fixture()
        row=case.tick(stage='waiting',done=None,registration=None,reason='Invalid panel clearance')
        self.assertEqual(row['state'],'disputed')
        self.assertEqual(case.tick(at=case.t)['state'],'disputed')
        self.assertFalse(any(case.cache['diagnostic_ack']['accepted']))
