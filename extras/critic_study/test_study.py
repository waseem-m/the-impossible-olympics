"""Regression checks with synthetic outcomes, no access to confirmed races."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from finish_line import data, selection
from tier1.common import save, sha, read
from . import service, core, campaign, confirm, route, report, learning


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    @staticmethod
    def results(n, cases, rate=1., speed=4.):
        result=[]
        for j,q in enumerate(cases):
            finish = (j%10)/10 < rate
            result.append(dict(q,finish=finish,physics=1,start=q['key'],distance=n*24,
                               time=n*24/speed if finish else None,
                               layout=[list(x) for x in data.layout(q)],metres=n*24 if finish else 8,
                               failure=None if finish else 'contact'))
        return result

    def test_no_overlap(self):
        all_keys = set()
        for stage in ('dev','validation',*core.STAGES):
            keys = {q['key'] for q in core.cases(stage,1)}
            self.assertEqual(keys,{q['key'] for q in core.cases(stage,2)})
            self.assertFalse(keys & all_keys)
            all_keys.update(keys)
        final = {q['key'] for stage in ('test0','test1','test2') for q in data.panel(stage,1)}
        self.assertFalse(final & all_keys)
        self.assertEqual(len(all_keys),528+176+72)
        self.assertFalse(all_keys & {k+15000000 for k in all_keys})
        self.assertTrue(all(k+15000000 < 2**31 for k in all_keys))

    def test_decline_and_reversal(self):
        def sample(rate=1.,speed=4.):
            return {n:self.results(n,core.cases('dev',n),rate,speed) for n in (1,2)}
        self.assertTrue(route.trend(sample(),sample(.9))['improves'])
        self.assertFalse(route.trend(sample(1.,3.),sample(.9))['improves'])
        self.assertFalse(route.trend(sample(.8),sample())['improves'])
        course=[dict(parent='x',width=64,seed=1,distance=48,tier='hard',age=j,rate=r,
                     parent_delta=r-.75) for j,r in [(1,.9),(2,.5)]]
        report.longitudinal(course)
        self.assertAlmostEqual(course[1]['loss_from_peak'],.4)
        self.assertAlmostEqual(course[1]['completion_auc'],.7625)

    def test_preconfirmation_guard(self):
        save(self.out/'confirmation-lock.json',{})
        with self.assertRaises(RuntimeError):
            route.extension(self.out)
        save(self.out/'extension.json',dict(extend=[]))
        self.assertFalse(route.extension(self.out)['extend'])
        with self.assertRaises(KeyError):
            confirm.lock(self.out,{},{})

    def test_selection_reversal(self):
        ids = ['Mix2']+[core.label('Mix2',128,1,a) for a in core.AGES]
        for i in ids:
            for n in (1,2):
                v = self.results(n,core.cases('validation',n),1 if i==ids[-2] else .8)
                save(data.receipt(self.out,'validation',n,i),dict(rows=v))
        table=selection.stats(self.out,'validation',ids)
        self.assertEqual(route.best(self.out,table,'Mix2',128,1),ids[-2])

    def test_only_development_can_extend(self):
        def development(out,stage,n,i):
            self.assertEqual(stage,'dev')
            return self.results(n,core.cases('dev',n),1 if i.endswith('-'+str(core.END)) else .8)
        for p in core.BLOCKS:
            for _,w,s in core.jobs_for(p):
                path=self.out/p/str(w)/str(s)
                save(path/f'cost-{core.END}.json',dict(seconds=3500))
        fake={s:{n:{t:dict(rate=.8,pace=3.5) for t in data.TIERS}
                 for n in (1,2)} for s in core.SEEDS}
        with patch.object(route,'rows',development),patch.object(route,'stats',side_effect=lambda o,t,ids:dict(zip(ids,fake.values()))), \
             patch.object(route,'folder',lambda o,p,w,s,a:o/p/str(w)/str(s)), \
             patch.object(route.time,'time',return_value=core.TARGET-24000):
            res=route.extension(self.out)
        self.assertEqual(len(res['extend']),2)
        self.assertTrue(all(r['rank'][0]==3 for r in res['choices'].values()))
        self.assertEqual(res,route.extension(self.out))

    def test_checkpoint_opportunities(self):
        def training(o,table,p,w,s):
            return core.label(p,w,s,core.AGES[-2])
        with patch.object(route,'stats',return_value={}),patch.object(route,'best',side_effect=training), \
             patch.object(route,'quality',return_value=(True,0)):
            save(self.out/'extension.json',dict(extend=['Fast',128]))
            q=route.select(self.out,{},read(self.out/'extension.json'))
        self.assertEqual(len(q['selected']),21)
        self.assertEqual(len(q['nominees']),7)
        self.assertEqual(len(q['methods']),9)
        self.assertEqual(len(q['methods']['Fast-128-deep']),3)
        for p in q['methods']['Mix2-128-selected']:
            self.assertTrue(p['control'].endswith('-6291456'))
            self.assertTrue(p['treatment'].endswith('-6291456'))

    def test_learning(self):
        d=learning.errors(np.array([0.,1.]),np.array([1.,2.]))
        self.assertEqual(d['bias'],-1)
        self.assertEqual(d['rmse'],1)
        self.assertIsNone(learning.errors(np.ones(2),np.ones(2))['explained_variance'])
        self.assertEqual(list(learning.phases([2,5,6,7],[(6,32)])),
                         ['other','approach','crossing','landing'])

    def test_optional_does_not_block(self):
        from unittest.mock import MagicMock
        gate=MagicMock()
        gate.finished.exists.return_value=True
        self.assertTrue(service.blocked(self.out,gate))
        save(self.out/'complete.json',dict(verdict='bad'))
        self.assertTrue(service.blocked(self.out,gate))
        save(self.out/'verdict.json',{})
        save(self.out/'complete.json',dict(verdict=sha(self.out/'verdict.json')),replace=True)
        save(self.out/'spring/gate.json',dict(admit=True))
        self.assertIsNone(service.blocked(self.out,gate))
        gate.finished.exists.return_value=False
        self.assertTrue(service.blocked(self.out,gate))
        main=MagicMock(limit=service.LIMIT-6)
        with patch.object(service.spring,'secondary',side_effect=RuntimeError('optional')):
            service.optional(self.out,MagicMock(),main)
        self.assertEqual(main.limit,service.LIMIT)
        self.assertEqual(read(self.out/'spring/recovery-status.json')['status'],'unresolved')

    def test_combined_budget(self):
        from unittest.mock import Mock
        gate=Mock()
        share=service.Share(gate)
        share.reserve('spring',6)
        share.reserve('critic',service.LIMIT-6)
        gate.claim.assert_called_with(service.LIMIT)
        with self.assertRaises(AssertionError):
            share.reserve('critic',service.LIMIT-5)
        share.reserve('spring',0)
        gate.claim.assert_called_with(service.LIMIT-6)
        share.reserve('critic',service.LIMIT)
        gate.claim.assert_called_with(service.LIMIT)

    def test_release_and_spring(self):
        with patch.object(campaign,'OLD',self.out),patch.dict('os.environ',OLYMPICS_CAPACITY_DIR=str(self.out)):
            gate=campaign.gate()
            gate.finished.touch()
            self.assertTrue(campaign.handoff())
            save(self.out/'verdict.json',{})
            save(self.out/'complete.json',dict(verdict=sha(self.out/'verdict.json')))
            save(self.out/'spring/gate.json',dict(admit=True))
            self.assertIn('Spring',campaign.handoff())
            save(self.out/'spring/exploratory.json',{})
            self.assertIsNone(campaign.handoff())
            gate.begin()
            gate.claim(12)
            self.assertEqual(gate.demand(),12)
            gate.release(post_stop=True)
            self.assertEqual(gate.demand(),12)
            gate.release()
            self.assertTrue(gate.finished.exists())
            # Dead PID cleanup never touches the original coordinator's lease.
            save(self.out/'final-owner.json',[1,'old'])
            gate.finished.unlink()
            save(gate.lease,[999999999,'dead'])
            save(gate.request,[999999999,'dead',12],replace=True)
            gate.release(post_stop=True)
            self.assertEqual(gate.demand(),0)
            self.assertTrue((self.out/'final-owner.json').exists())

    def test_sealed_comparison_and_render(self):
        records={k:dict(checksum=k,schema='legacy',view='',recipe={},base_id='Mix2')
                 for k in ('child','control','Mix2','Living','Fast','Living2','Geometry','Wide')}
        for key in ('protocol','extension'):
            save(self.out/(key+'.json'),dict(at='fixture',extend=[]))
        group = {'Mix2-128-fixed':[dict(treatment='child',control='control',parent='Mix2',seed=1)]}
        info = dict(methods=group,extension=sha(self.out/'extension.json'))
        save(self.out/'selection.json',info)
        save(self.out/'shortlist.json',dict(records=records,selection=dict(names=['Mix2'])))
        with patch.object(confirm,'OLD',self.out):
            seal=confirm.lock(self.out,records,info)
        for i,r in records.items():
            for n in (1,2):
                for t in core.STAGES:
                    v=self.results(n,core.cases(t,n),.9 if i=='child' else .6 if i=='control' else 1.)
                    save(data.receipt(self.out,t,n,i),dict(id=i,checkpoint=i,identity=data.identity(r),
                        adapter=data.VERSION,lock=sha(self.out/'confirmation-lock.json'),rows=v,worker_seconds=1.,
                        semantics=data.semantics(),row_hash=data.digest(v),panel=data.digest(core.cases(t,n))))
                    path=data.receipt(self.out,t,n,i)
                    save(path.with_suffix('.proof'),dict(sha=sha(path)))
        resumed=confirm.lock(self.out,{}, {})
        self.assertEqual(seal,resumed)
        confirm.assess(self.out,resumed)
        v=read(self.out/'verdict.json')
        self.assertFalse(v['claims']['child']['parent_gain'])
        self.assertFalse(v['claims']['child']['champion'])
        self.assertEqual(v['claims']['child']['beats_control'],['control'])
        with patch.object(report,'LOCAL',self.out):
            report.render(self.out)
        self.assertIn('without a demonstrated parent gain',(self.out/'LATEST.md').read_text())
        save(self.out/'extension.json',dict(extend=['Fast',128]),replace=True)
        with self.assertRaises(AssertionError):
            confirm.lock(self.out,{}, {})


if __name__ == '__main__':
    unittest.main()
