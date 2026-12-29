"""Synthetic post-drain evidence, uncertainty and dispatcher timing cases."""
from copy import deepcopy
import unittest

from . import app, capacity, diagnostic as d, follow, parallel


def panel(t, duration=90):
    return dict(scored_at=t-1200, concurrent=True, drain=None, restore=None,
                reason=None, reserve=900, refresh=t-600, cohorts=0, qualified=True,
                trial=True, count=36288, dashboard_seconds=duration, panel=dict(at=t),
                reports=[0]*4, endpoint={}, withdrawn=False, veto=False)


def running(t, done=50, active=2, slots=8):
    return dict(panel(t),drain=t-900, restore=t-870, reason='Scoring drained', scope='handoff',
                refresh=t-300, verified_at=t-210, cohorts=12, diagnostic_unit=10,
                review_verified=True, review_at=t-170, trial_verified=True,
                endpoint=dict(at=t-1,stage='score-0',done=done,active=active,
                              slots=slots, registration='current',reason='score-0'))


def snapshot(p,t):
    return dict(after=p, now=t, grant=dict(visual=0,critic_requested=0))


class Sensitivity(unittest.TestCase):
    def test_dashboard_duration_before_and_after_review(self):
        t=follow.cut(29,17,30)
        ready=[follow.cut(29,18,58),follow.cut(29,18,19),follow.cut(29,20,16)]
        for duration in (161,175,192):
            p=panel(t,duration)
            warnings=[]
            rows,_=follow.evidence(snapshot(p,t),ready,warnings)
            for row in rows[-2:]:
                self.assertLess(row['low'],row['eta'])
                self.assertEqual(row['high'] is None,duration>161)
            if duration>161:
                self.assertTrue(any('Unknown late' in w and 'dashboard' in w for w in warnings))
            p=running(t)
            p['dashboard_seconds']=duration
            rows,_=follow.evidence(snapshot(p,t),[t]*3,[])
            self.assertGreater(rows[-1]['high'],rows[-1]['eta'])

    def test_only_recognized_missing_authorization_can_override_dispatcher_hold(self):
        t=follow.cut(29,15)
        for pending,issue,held in ((False,'dispatcher hold',True),(True,'dispatcher hold',False),
                                   (True,'owner or allocation transition',True)):
            p=dict(panel(t),authorization_wait=pending,sample_issue=issue)
            rows,_=follow.evidence(snapshot(p,t),[t]*3,[])
            self.assertEqual(rows[-1]['eta'] is None,held)
            self.assertEqual(rows[2]['eta'] is None,held)

    def test_no_symmetric_fallback(self):
        t=follow.cut(29,15)
        for i,bound,other in ((1,'low','high'),(2,'high','low')):
            ready=[t,t,t]
            ready[i]=None
            rows,_=follow.evidence(snapshot(panel(t),t),ready,[])
            for row in rows[1:]:
                self.assertIsNone(row[bound])
                self.assertIsNotNone(row[other])
                self.assertIsNotNone(row['eta'])


class ProofHistory(unittest.TestCase):
    def setUp(self):
        self.t=t=follow.cut(29,15)
        self.base=running(t,528,0,0)
        self.base.update(reports=[t-90,t-80,t-70,t-60],report_ids=list('abcd'))
        self.base['endpoint'].update(stage='complete',reason='All four groups verified')
        self.cache={}

    def tick(self, *, changes=None, **ep):
        p=deepcopy(self.base)
        p.update(changes or {})
        p['endpoint'].update(ep)
        s=snapshot(p,self.t)
        app.update_panel(s,self.cache,[])
        self.warnings=[]
        self.rows,_=follow.evidence(s,[self.t]*3,self.warnings)
        self.p=p
        self.projected=s['projected']
        return self.rows[-1]

    def test_first_last_and_same_mtime_replacements_remain_disputed(self):
        for key in ('reports','report_ids'):
            for index in (0,3):
                self.cache={}
                initial=self.tick()
                proof=deepcopy(self.cache['diagnostic_ack'])
                changed=self.base[key].copy()
                changed[index]=self.t-2 if key=='reports' else 'replacement'
                disputed=self.tick(changes={key:changed})
                self.assertIn(f'Changed report {index+1}',disputed['note'])
                for row in (disputed,self.tick(),self.tick()):
                    self.assertEqual((row['state'],row['eta']),('disputed',None))
                    self.assertEqual(row['historical_at'],initial['eta'])
                    self.assertNotIn('diagnostic',self.projected)
                for k in ('markers','ids','accepted','scored_at'):
                    self.assertEqual(self.cache['diagnostic_ack'][k],proof[k])

    def test_dispatcher_rejects_an_unchanged_marker(self):
        self.tick()
        self.tick(reason='Changed report')
        row=self.tick(at=self.t)
        self.assertEqual(row['state'],'disputed')
        self.assertIn('Changed report',row['note'])
        self.assertTrue(any('Changed report' in w for w in self.warnings))
        self.assertEqual(row['historical_at'],self.t-1)

    def test_a_busy_or_regressed_heartbeat_cannot_accept_new_reports(self):
        self.tick(stage='report-3',reason='report-3',active=1,slots=1)
        for ep in (dict(reason='Dashboard refreshing'),dict(reason='database is locked'),
                   dict(at=self.t-2),dict(at=self.t+1)):
            row=self.tick(**ep)
            self.assertEqual(row['state'],'blocked')
            self.assertIn('3 / 4',row['note'])
        self.assertEqual(self.tick(at=self.t)['state'],'complete')

    def test_dispute_on_restart_survives_registration_readback(self):
        row=self.tick(stage='waiting',done=None,registration=None,reason='Changed report')
        self.assertEqual(row['state'],'disputed')
        self.assertEqual(self.tick()['state'],'disputed')
        self.assertFalse(any(self.cache['diagnostic_ack']['accepted']))

    def test_handoff_and_registration_conflicts_keep_history(self):
        for fields in (dict(restore_valid=False),dict(reason='Manual restoration'),
                       dict(scope='changed'),dict(restore=None),dict(drain=self.t-901),
                       dict(scope=None),{}):
            self.cache={}
            self.tick()
            row=self.tick(changes=fields,registration='current' if fields else 'new')
            self.assertEqual(row['state'],'disputed')
            self.assertEqual(row['historical_at'],self.t-1)
            self.assertEqual(self.tick()['state'],'disputed')

    def test_restarts_keep_a_count_without_creating_reports(self):
        self.tick(stage='report-3',reason='report-3',active=1,slots=1)
        self.assertEqual(self.rows[-2]['state'],'complete')
        self.assertEqual(self.rows[-1]['state'],'conditional')
        for registration in (None,'current',None):
            row=self.tick(stage='waiting',done=None,registration=registration,
                          reason='Waiting for post-panel checks')
            self.assertIn('3 / 4',row['note'])
            self.assertEqual(self.p['last_known_batches'],528)
            self.assertIn('last observed 8,448',self.rows[-2]['note'])
            self.assertEqual(self.rows[-2]['eta'],self.t-1)
        self.assertEqual(self.tick()['state'],'complete')

    def test_stale_impossible_and_regressing_proof(self):
        for bad in (dict(at=self.t+1),dict(at=self.t-181),dict(done=True),dict(done=527),
                    dict(stage='waiting'),dict(stage='trial'),dict(stage='score-0'),
                    dict(total=529),dict(registration=None),dict(stage='report-1')):
            self.assertEqual(self.tick(**bad)['state'],'blocked')
            self.assertFalse(any(self.p['acknowledged']))
        self.tick()
        row=self.tick(stage='score-0',reason='score-0',done=1,at=self.t)
        self.assertEqual(row['state'],'disputed')
        self.assertIn('regressed',row['note'])
        self.assertEqual(self.rows[-2]['state'],'disputed')

    def test_withdrawal_blocks_new_proof_and_preserves_history(self):
        self.tick(stage='report-3',reason='report-3',active=1,slots=1)
        for flag in ('withdrawn','veto'):
            row=self.tick(changes={flag:True})
            self.assertEqual(row['state'],'blocked')
            self.assertIn('3 / 4',row['note'])
            self.assertFalse(self.projected.get('diagnostic'))
            self.assertEqual(self.rows[-2]['eta'],self.t-1)

    def test_preceding_drain_cannot_certify_current_work(self):
        t=self.t
        p=running(t,1)
        s=snapshot(p,t)
        prior=dict(version=capacity.VERSION,phase='diagnostic',at=t-1000,diagnostic_at=t-1001,
                   diagnostic=8448,registration='current',scope='previous',drain=t-1500)
        current=dict(prior,at=t,diagnostic_at=t-1,diagnostic=16,scope='handoff',drain=p['drain'])
        capacity.prepare(s,[prior,current],{})
        app.update_panel(s,{},[])
        rows,_=follow.evidence(s,[t]*3,[])
        self.assertNotEqual(rows[-2]['state'],'complete')
        self.assertIn('16 / 8,448',rows[-2]['note'])


class Dispatcher(unittest.TestCase):
    def test_current_target_and_revocations(self):
        t=follow.cut(29,15)
        for active,slots,delay in ((0,8,12),(2,8,9),(8,8,0),(8,2,9),(8,0,12)):
            p=running(t,520,active,slots)
            p['reports']=[t-80,t-60,t-40,0]
            p['endpoint'].update(stage='score-3',reason='score-3')
            rows,_=follow.evidence(snapshot(p,t),[t]*3,[])
            self.assertIn(f'{active} active · target {slots}',rows[-2]['note'])
            self.assertEqual(rows[-2]['eta'],t+delay+10)
            if active>slots:
                self.assertIn('revoking',rows[-2]['note'])

    def test_future_refresh_restarts_with_only_one_pair(self):
        t=follow.cut(29,15)
        p=running(t,520,8)
        p['reports']=[t-80,t-60,t-40,0]
        p['endpoint'].update(stage='score-3',reason='score-3')
        p['last_refresh_start']=t-595
        row=d.project(p,t,p['drain'],21,1.)
        self.assertEqual(row[d.SCORE],t+10+90+9)
        self.assertAlmostEqual(row['diagnostic_workers']['15']*900,80+75)

    def test_temporary_freezes_end_and_reopen_gradually(self):
        for cut in follow.CHECKS:
            t=cut-120
            p=running(t,520,0,0)
            p['reports']=[t-80,t-60,t-40,0]
            p['endpoint'].update(stage='score-3',reason='Rollback, withdrawal, protected work or time reserve')
            row=d.project(p,t,p['drain'],21,1.)
            # Calendar refresh extends the 60-second hold to 90.
            self.assertEqual(row[d.SCORE],cut+90+9+10)
            self.assertEqual(row['projected']['15'],8448)

    def test_executable_horizons_stop_while_hypothetical_finish_remains(self):
        for reserve in (900,1200):
            stop=follow.FREEZE-2*reserve
            for offset in (-60,0,60):
                t=stop+offset
                p=running(t,50,2 if offset<0 else 0)
                p['reserve']=reserve
                if offset>=0:
                    p['endpoint'].update(slots=0,reason='Rollback, withdrawal, protected work or time reserve')
                s=snapshot(p,t)
                rows,limit=follow.evidence(s,[t]*3,[])
                self.assertEqual(limit,stop)
                self.assertEqual(rows[-1]['state'],'outside window')
                counts=s['projected']['diagnostic']
                seconds=s['projected']['workers']['60']*3600
                self.assertEqual(len(set(counts.values())),1)
                if offset<0:
                    self.assertEqual(counts['15'],800+40*16)
                    self.assertEqual(seconds,444)
                else:
                    self.assertEqual((counts['15'],seconds),(800,0))

    def test_tighter_reported_deadline_wins(self):
        t=follow.cut(29,15)
        p=running(t)
        p['endpoint']['deadline']=t+10
        s=snapshot(p,t)
        _,stop=follow.evidence(s,[t]*3,[])
        self.assertEqual(stop,t+10)
        self.assertEqual(s['projected']['diagnostic']['15'],800)
        self.assertAlmostEqual(s['projected']['workers']['15']*900,44)

    def test_parallel_background_and_workers_respect_the_same_stop(self):
        stop=follow.cut(30,17,30)
        p=dict(panel=dict(residual=8),count=0,observed_active=2,panel_unit=10)
        for remaining in (60,0,-60):
            path=parallel.project(p,stop-remaining,[],8)
            self.assertGreaterEqual(path['score'],stop)
            self.assertTrue(all(end<=remaining for _,end,_ in path['background']))
            self.assertEqual(len(set(path['panel'].values())),1)
            if remaining>0:
                self.assertEqual(path['background'][:3],[(0,3,2),(3,6,4),(6,9,6)])
                self.assertEqual(path['workers']['60']*3600,444)
                self.assertEqual(path['panel']['60'],40*16)
            else:
                self.assertEqual(path['panel']['60'],0)
                self.assertFalse(any(path['workers'].values()))
