"""In-memory observer checks. No production inputs or dispatcher imports."""
import unittest

from . import app, follow


class Diagnostic313(unittest.TestCase):
    def setUp(self):
        self.now=t=follow.cut(29,15)
        self.ep=dict(at=t-2, registration='original', stage='score-0', reason='score-0',
                     slots=8, active=8, done=1)
        self.p=dict(drain=t-900, restore=t-870, reason='Scoring drained', reserve=900,
                    refresh=t-300, verified_at=t-210, published_at=t-190, cohorts=12,
                    count=36288, scored_at=t-1100, dashboard_seconds=90, panel={}, reports=[0]*4,
                    endpoint=self.ep, withdrawn=False, veto=False, diagnostic_unit=10)
        self.cache={}

    def issue(self, stage, done, **edits):
        self.ep.update(stage=stage,done=done,reason=stage)
        self.ep.update(edits)
        s=dict(after=self.p,now=self.now,grant=dict(visual=0,critic_requested=0))
        app.update_panel(s,self.cache,[])
        rows,_=follow.evidence(s,[self.now-1000]*3,[])
        self.projected=s['projected']
        return rows[-1]

    def test_no_ack_until_dispatcher_advances(self):
        t=self.now
        self.p['reports']=[t-40,t-30,t-20,t-10]
        report=self.issue('report-3',528)
        self.assertIn('3 / 4',report['note'])
        self.assertEqual(report['eta'],t+75)
        report=self.issue('complete',528,reason='All four groups verified',slots=0,active=0)
        self.assertIn('4 / 4',report['note'])
        self.assertEqual((report['state'],report['eta']),('complete',t-2))
        self.assertEqual(self.issue('complete',528,at=t)['eta'],t-2)

    def test_ack_needs_contiguous_files_and_current_evidence(self):
        t=self.now
        for stamp in (0,t-1,t+1,t-880):
            self.p['reports']=[t-40,stamp,t-20,t-10]
            row=self.issue('complete',528)
            self.assertEqual(row['state'],'blocked')
            self.assertIn('1 / 4',row['note'])
        self.p['reports']=[t-40,t-30,t-20,t-10]
        self.assertEqual(self.issue('complete',528,at=t-400)['state'],'blocked')
        self.assertEqual(self.issue('complete',528,at=t,registration=None)['state'],'blocked')

    def test_finished_dispatcher_restart_only_retains_previously_observed_reports(self):
        t=self.now
        self.p['reports']=[t-40,t-30,t-20,t-10]
        self.issue('complete',528,active=0,slots=0)
        after=self.issue('complete',528,at=t,registration=None)
        self.assertEqual((after['state'],after['eta']),('complete',t-2))
        self.p['reports'][3]+=1
        row=self.issue('complete',528,registration=None)
        self.assertEqual((row['state'],row['historical_at']),('disputed',t-2))
        self.assertIn('Changed report 4',row['note'])

    def test_restart_retains_matching_proofs_only(self):
        t=self.now
        self.p['reports']=[t-200,t-180,t-160,0]
        self.issue('score-2',265)
        self.assertEqual(self.p['acknowledged'],[t-2,t-2,0,0])
        self.issue('waiting',None,registration=None,slots=0,active=0)
        self.assertEqual(self.p['acknowledged'],[t-2,t-2,0,0])
        self.p['reports'][1]+=1
        self.issue('waiting',None)
        self.assertEqual(self.p['acknowledged'],[t-2,0,0,0])
        self.issue('waiting',None,registration='different')
        self.assertFalse(any(self.p['acknowledged']))
        self.issue('score-2',265)
        self.p['drain']+=1
        self.issue('waiting',None,registration=None)
        self.assertFalse(any(self.p['acknowledged']))

    def test_zero_grant_and_refresh_then_ramp(self):
        t=self.now
        self.p['reports']=[t-40,t-30,t-20,0]
        times=[]
        for n in (0,1,3,8):
            row=self.issue('score-3',520,slots=n,active=n)
            times.append(row['eta']-t)
        self.assertEqual(times,[97,95,94,85])
        held=self.issue('score-3',520,slots=0,active=0,reason='Dashboard refreshing')
        self.assertGreater(held['eta'],t+97)
        self.assertEqual(self.issue('score-3',520,slots=8,active=8)['eta'],t+85)

    def test_unresolved_or_unknown_holds_do_not_project_worker_grants(self):
        for reason in ('Unverified diagnostic exit','Changed admission evidence',
                       'Lost panel review or simulator parity','Lost restricted authorization',
                       'Unknown error','Arena requests have priority'):
            self.setUp()  # Each independent failure starts from a clean registration.
            row=self.issue('score-0',5,slots=0,active=0,reason=reason)
            state='blocked' if reason in ('Unknown error','Arena requests have priority') else 'disputed'
            self.assertEqual((row['state'],row['eta']),(state,None))
            self.assertNotIn('diagnostic',self.projected)
        row=self.issue('score-0',5,slots=0,active=0,reason='database is locked')
        self.assertEqual(row['state'],'conditional')
        self.assertGreater(self.projected['diagnostic']['15'],5*16)
