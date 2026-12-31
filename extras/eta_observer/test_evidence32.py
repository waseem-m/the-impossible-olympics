"""Observer 3.2. The only inputs are producer-shaped disposable metadata."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import accuracy, app, capacity, diagnostic, follow, forecast, graph, observe, signals, view
from .test_isolation import fixture, write


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.now=t=follow.cut(29,19)
        self.c,self.v,self.a=fixture(self.root,t)
        self.cache={}
        self.s,self.rows=observe.read_inputs(self.root,self.cache,t)
        self.s.update(route=(),blocks=dict.fromkeys(graph.STUDIES,0))
        self.snap=self.s['snap']

    def marker(self,name,at):
        p=self.c/'receipts'/(sha256(name.encode()).hexdigest()+'.json')
        write(p,{})
        os.utime(p,(at,at))
        return p

    def report(self):
        row=forecast.report(self.s,self.rows,[],dict(chosen='previous'))
        return row,{x['name']:x for x in row['stages']}

    def accept(self,age=65):
        t=self.now
        self.s['done']['review/package']=t-age
        self.snap['expected']['all']=self.snap['slower']['all']=t-age+1
        self.snap.update(phase='mandatory studies verified')
        self.s['grant'].update(corrected=0,supplementary=0,epoch='a',pid=9)
        p=self.s['after']
        p.update(concurrent=True,retired=True,qualified=True,trial=True,scored_at=t-600,
                 count=36288,sample_issue='dispatcher hold')
        p['panel'].update(at=t-1,owner=[9],epoch='a',stage='full',active=0,
            mode='protected-only',retired=True,reason="[Errno 2] No such file or directory: '/a/release-authority.json'")

    def test_replaced_package_receipt_and_accepted_closure(self):
        t=self.now
        def observe_at(**changes):
            write(self.c/'status.json',dict(self.snap,**changes))
            s,rows=observe.read_inputs(self.root,self.cache,t)
            return s,forecast.observed_milestones(s,[],[])
        name='review/package'
        p=self.marker(name,t-500)
        self.assertNotIn(name,observe_at()[1])
        p.unlink()
        self.assertIsNone(observe_at()[0]['package_receipt'])
        p=self.marker(name,t-5)
        self.snap['expected']['all']=self.snap['slower']['all']=t-4
        for phase in ('mandatory studies verified','execution closed'):
            self.assertEqual(observe_at(phase=phase)[1][name],t-4)
        p.unlink()
        self.assertEqual(observe_at()[0]['disputed'][name],t-4)
        self.marker(name,t-5)
        self.assertEqual(observe_at()[0]['disputed'][name],t-4)

    def test_study_marker_before_acceptance_and_status_race(self):
        t=self.now
        key='complete/Final'
        self.s['done'][key]=t-8
        for when in (t,t+1,t-10):
            self.snap['expected']['Final']=self.snap['slower']['Final']=when
            self.assertEqual(self.report()[1]['Final Robustness']['state'],'pending')
        self.snap['expected']['Final']=self.snap['slower']['Final']=t-7
        self.assertEqual(self.report()[1]['Final Robustness']['actual'],t-7)

    def test_only_specific_wait_is_safe(self):
        self.accept()
        row,st=self.report()
        self.assertEqual(row['release']['state'],'pending')
        self.assertIsNotNone(st['Panel drainage']['eta'])
        base=deepcopy(self.s)
        for change in (dict(epoch='other'),dict(owner=[2]),dict(at=self.now-15),
                       dict(active=1),dict(reason='Access denied'),
                       dict(reason="[Errno 2] No such file or directory: 'other.json'")):
            self.s=deepcopy(base)
            self.s['after']['panel'].update(change)
            self.assertIsNone(self.report()[1]['Panel drainage']['eta'],change)
        self.s=base
        self.s['after']['veto']=True
        self.assertIsNone(self.report()[1]['Panel drainage']['eta'])

    def test_matrix_independent_of_remote_post(self):
        self.accept()
        self.s['authority']=True
        self.s['after'].update(sample_issue=None,panel=dict(at=self.now))
        self.s['gates'].update(matrix=None,matrix_error='revoked')
        row,st=self.report()
        self.assertIsNone(st['Panel drainage']['eta'])
        self.assertIsNone(st[follow.DIAG]['eta'])
        self.assertIsNotNone(st[follow.PUBLISH]['eta'])
        self.assertEqual(st[follow.PACKAGE]['state'],'complete')

    def test_authorization_conditions_and_exclusive_ttl(self):
        self.accept()
        for delta in (599,600,601,-1):
            self.s['gates']['at']=self.now-delta
            self.assertEqual(bool(signals.delivery(self.s,panel=True)),delta!=599)
        self.s['gates']['at']=self.now
        for bad in (dict(science=None),dict(delivery=None),dict(pending=['G9']),
                    dict(disarmed=True),dict(failure='failed'),dict(passed=['G1'])):
            with patch.dict(self.s['gates'],bad):
                self.assertIsNotNone(signals.delivery(self.s,panel=True))
        self.snap['review']=dict(self.s['gates'],science='other')
        self.assertIsNotNone(signals.delivery(self.s,panel=True))

    def test_post_start_cutoff_backoff_and_in_flight(self):
        close=follow.CLOSE
        s=dict(intent=True,posted=None,now=close-300,
               failure=dict(at=close-600,attempts=1))
        dates,state=forecast.post(s,[close-1200]*3,[])
        self.assertEqual(state,'hypothetical')
        self.assertGreaterEqual(dates[0],close+1200)
        s['failure'].update(attempts=3)
        self.assertEqual(forecast.post(s,dates,[])[1],'blocked')
        s.update(failure={},now=close+600)
        self.assertEqual(forecast.post(s,[close]*3,[])[1],'conditional')
        s['now']+=1
        self.assertEqual(forecast.post(s,[close]*3,[])[1],'hypothetical')
        s['posted']=close+601
        self.assertEqual(forecast.post(s,[close]*3,[])[1],'complete')

    def test_unpriced_dependency_masked(self):
        self.s['unpriced']=['seal/I']
        row,st=self.report()
        self.assertIsNotNone(st['Final Robustness']['eta'])
        for k in ['Critic I','Critic II','Critic III',follow.PACKAGE,follow.PUBLISH]:
            self.assertIsNone(st[k]['eta'])
        self.assertFalse(row['scenarios'])

    def test_dispute_cannot_reissue_authority(self):
        self.accept()
        self.s.update(authority=True)
        self.report()
        self.s['done'].pop('review/package')
        row,st=self.report()
        self.assertEqual(st[follow.PACKAGE]['state'],'disputed')
        self.assertIsNone(st[follow.PUBLISH]['eta'])
        self.assertIsNone(st[follow.DIAG]['eta'])


class Scoring(unittest.TestCase):
    def test_one_policy_for_all_versions(self):
        def row(t,state,**kwargs):
            return dict(at=t,asof=t,issued_at=t+1,model_version='v'+str(t%2),legacy=119,
                        stages=[dict(name=follow.PACKAGE,state=state,**kwargs)])
        history=[row(0,'hypothetical',eta=105),row(1,'conditional',eta=150,low=30,high=None),
                 row(2,'projected',eta=95,low=80,high=110),row(3,'outside window',eta=122),
                 row(4,'pending',eta=100),row(101,'complete',eta=100,actual=100)]
        m=accuracy._milestones(history)[follow.PACKAGE]
        each=accuracy.concurrent(history,[],150)
        self.assertEqual(m['n'],sum(x['milestones'][follow.PACKAGE]['n'] for x in each.values()))
        self.assertEqual((m['n'],m['range_n'],m['legacy_n']),(2,1,2))
        self.assertEqual(m['mae_minutes'],m['matched_mae_minutes'])
        history.append(row(140,'disputed',eta=None))
        self.assertEqual(accuracy._milestones(history)[follow.PACKAGE]['n'],0)
        self.assertTrue(all(x['milestones'][follow.PACKAGE]['n']==0
                            for x in accuracy.concurrent(history,[],150).values()))

    def test_counter_registrations_cannot_be_combined(self):
        frames=[dict(at=901,diagnostic_at=900,diagnostic=8448,scope='old',registration='aa'),
                dict(at=902,diagnostic_at=900,diagnostic=16,scope='new',registration='bb')]
        item=dict(at=0,model_version='new',projected=dict(diagnostic={'15':16}))
        def errors(**scope):
            return accuracy.concurrent([dict(item,telemetry=scope)],frames,950)['new']['diagnostic']['15']
        self.assertEqual(errors()['n'],0)
        self.assertEqual(errors(scope='new',registration='bb')['mae'],0)
        self.assertEqual(errors(scope='new',registration='aa')['n'],0)
