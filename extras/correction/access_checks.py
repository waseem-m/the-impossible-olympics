"""Use a real disposable ledger and saved policy identities, never a test bank."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import os
import torch
from . import access_identity as ident, earlier, ancestry, inventory, provenance, continuity
from .ledger import Board, atomic, keyfile
from .coverage import plan_for
from .native_plan import signature
from .provenance import checksum, digest

class Access(TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.base=base=Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.db=b=Board(base)
        self.addCleanup(b.db.close)
        for module,field,value in [(ident,'LOCAL',base),(ident,'OUT',base),(ident,'O',base),
            (inventory,'OUT',base),(provenance,'LOCAL',base),(earlier,'DEST',base/'native'),
            (earlier,'Board',lambda:b),(earlier,'semantics',lambda:'fixture')]:
            stack.enter_context(patch.object(module,field,value))
        self.spec=spec=dict(seed=193611,arm='mixed',parent=dict(checksum='parent'))
        self.study=study='hurdle-access-v4'
        reg=base/('overnight-'+study)/'registration.json'
        atomic(reg,dict(jobs=[spec],ages=[128,384]))
        atomic(base/'lineage.json',dict(access={study:dict(ages=[128,384],registration=checksum(reg))}))
        root='access/'+study+'/donor/193611-mixed'
        self.folder=folder=inventory.prior_run(root)
        atomic(folder/'origin.json',spec)
        points={}
        for age in (128,384):
            d=folder/f'age-{age:04}'
            d.mkdir()
            torch.save({'weight':torch.tensor([age])},d/'policy.pt')
            atomic(d/'complete.json',dict(age=age,checkpoint=checksum(d/'policy.pt')))
            points[str(age)]=ident.point(folder,spec,age)
        source=folder/'access-source.json'
        atomic(source,dict(study=study,bank='donor',binding='binding'))
        self.record('access/'+study+'/0',dict(folder=str(folder),points=points,source=checksum(source)))
        self.v=v=dict(source=spec['parent'],age=128,label=folder.name,relative=root+'/age-0128/policy.pt')
        self.g=g=dict(mode='reset',study=study,split='development',count=4,keys=[17],entries={'actor':v})
        self.path=folder/'age-0128/policy.pt'
        self.late=(folder/'age-0384/policy.pt').read_bytes()
        self.rows=[dict(p,physics='x',start='y',legal=False) for p in plan_for(g)]

    def record(self,job,result):
        b=self.db
        b.add(job,'access',1,{})
        token=b.claim(job)
        self.assertTrue(token)
        p=keyfile(self.base/'receipts',job,'.json')
        atomic(p,dict(task=job,token=token,result=result))
        b.end(token,'done',checksum(p))

    def test_swapped_actor_before_scoring_and_cache(self):
        with patch('overnight.hurdle_access.score',return_value=dict(rows=self.rows)) as score:
            earlier.evaluate(self.g,self.v,'fixture')
            score.assert_called_once()
            self.path.write_bytes(self.late)
            for call in (lambda:earlier.panel_eval(self.g,self.v),
                         lambda:earlier.evaluate(self.g,self.v,'fixture')):
                with self.assertRaisesRegex(ValueError,'policy checkpoint'):call()
            score.assert_called_once()

    def test_wrong_age_owner_and_swapped_record(self):
        self.assertEqual(ident.checkpoint(self.g,self.v),(self.path,checksum(self.path)))
        with self.assertRaisesRegex(ValueError,'participant'):
            ident.checkpoint(self.g,dict(self.v,age=384))
        with self.assertRaisesRegex(ValueError,'registration'):
            ident.checkpoint(self.g,dict(self.v,label='193612-mixed'))
        f=self.path.with_name('complete.json')
        atomic(f,dict(age=384,checkpoint=checksum(self.path)))
        with self.assertRaisesRegex(ValueError,'policy age'):ident.checkpoint(self.g,self.v)
        self.path.write_bytes(self.late)
        atomic(f,dict(age=128,checkpoint=checksum(self.path)))
        with self.assertRaisesRegex(ValueError,'original Access completion'):ident.checkpoint(self.g,self.v)

    def aggregate(self):
        plan=earlier.DEST/'fixture.json'
        atomic(plan,dict(design={'probe':self.g}))
        key=signature(self.g,self.v)
        out=earlier.path_for(key)
        atomic(out,dict(id=key,registration=checksum(plan),semantics='fixture',
                        actor=checksum(self.path),rows=self.rows,row_hash=digest(self.rows)))
        self.record('native/'+key,dict(sha=checksum(out)))
        return earlier.conclude('fixture',checksum(plan))

    def test_aggregation_accepts_original_actor(self):
        self.assertEqual(self.aggregate()['groups'],1)

    def test_aggregation_rejects_consistent_but_wrong_actor(self):
        self.path.write_bytes(self.late)
        with self.assertRaisesRegex(ValueError,'policy checkpoint'):self.aggregate()

    def test_same_seed_recovery_swap_before_restoring_lanes(self):
        from overnight import hurdle_access
        root=inventory.prior_run('access/self-starts')
        root.mkdir(parents=True)
        torch.save({'self':{},'borrowed':{}},root/'bank.pt')
        atomic(root/'bank.json',dict(sha=checksum(root/'bank.pt')))
        spec=dict(parent=self.spec['parent'],seeds=[193611,193612],banks=['self','borrowed'],ages=[128,384])
        reg=self.base/'overnight-self-starts/registration.json'
        atomic(reg,spec)
        atomic(self.base/'lineage.json',dict(access={'self-starts':dict(ages=spec['ages'],registration=checksum(reg))}))
        tokens=[]
        def capture(*args,**kw):
            tokens.append(os.environ['CORRECTION_RESUME'])
            raise continuity.Yielded
        with patch.dict(os.environ,{}),patch.object(ancestry,'valid_source'),patch.object(ancestry,'packet_ok'), \
             patch.object(hurdle_access,'fit',side_effect=capture),patch.object(ancestry,'O',self.base):
            for i in [0,1,2,3,0]:self.assertIsNone(ancestry.access('self-starts',i))
            self.assertEqual(tokens[0],tokens[4])
            self.assertEqual(len(set(tokens)),4)
            self.assertNotEqual(tokens[0],ident.binding('another-study','self',inventory.read(root/'bank.json'),self.spec,spec['ages']))
            for i in (0,1):
                os.environ['CORRECTION_RESUME']=tokens[i+2]
                target=root/'borrowed'/str(i)
                replay=target/'recover/1.pt'
                replay.parent.mkdir(parents=True)
                torch.save(dict(binding=tokens[i]),replay)
                atomic(replay.with_suffix('.json'),dict(file='1.pt',steps=1,sha=checksum(replay)))
                with patch.object(continuity,'packet_ok'),self.assertRaisesRegex(ValueError,'rollout training registration'):
                    continuity.learn(SimpleNamespace(env=None),2,target,[])
