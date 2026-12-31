"""Routing and native confirmations never borrow a historical outcome."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import native_plan as np, inventory, contracts as c, earlier,conditional,studies,baselines
from .ledger import Board
from .provenance import OUT
from finish_line import data
from critic_study import confirm

class Integrated(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book=inventory.read(OUT/'lineage.json') if (OUT/'lineage.json').exists() else inventory.plans()
    def test_registrations(self):
        groups={**np.prior_panels(self.book),**np.access_panels(self.book)}
        sealed={i for stage in c.STUDIES for b in range(3) for i in c.race_keys(stage,b)}
        for k,g in groups.items():
            if g['mode']=='reset':
                self.assertEqual(g['count'],96 if g['split']=='independent' else 48)
            elif g['mode']=='wide':
                self.assertEqual(g['count'],384 if g['split']=='independent' else 96)
            elif g['mode']=='sd':
                if g['split']=='independent':
                    self.assertEqual(len(g['cases']),176)
                else:self.assertEqual(g['cases'],data.panel('dev',g['line']//24))
            elif k.startswith('geometry/'):self.assertIn(g['count'],[48,144])
            else:self.assertIn(g['count'],[72,144])
            if g['split']=='independent':
                keys=g.get('keys') or [q['key'] for q in g.get('cases',[])]
                self.assertFalse(sealed.intersection(keys))
        with TemporaryDirectory() as tmp:
            d=Path(tmp);b=Board(d)
            with patch.object(earlier,'DEST',d),patch.object(earlier,'Board',return_value=b):
                for i in range(2):earlier.seal('earlier',groups)
            self.assertTrue(b.db.execute("SELECT 1 FROM task WHERE id='verified/earlier'").fetchone())
            b.db.close()
    def test_historical_frontiers_are_inputs_only_as_weights(self):
        for st in ['Final','I','II']:
            records={}
            ids=baselines.comparators(st,[],records.__getitem__,records.__setitem__)
            self.assertTrue(ids)
            self.assertEqual(set(records),set(ids))
            self.assertTrue(all(r['comparison']=='B' and 'base_id' not in r for r in records.values()))
    def test_no_parent_claim_on_fallback(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            x=[dict(key=k,tier=t,layout=[],physics=1,start='x',distance=24,finish=False,time=None,metres=2,failure='fall')
               for t,k in zip(data.TIERS,range(3))]
            r=dict(records={'P':{}},nominees={},references=['P'],methods={
               'paired-eligible':[dict(parent='P',control='P',treatment='P',seed=s) for s in c.SEEDS]})
            def rows(out,t,n,i,_):
                return [dict(x[k%len(x)],key=int(t[-1])*1000+k) for k in range(176)]
            with patch.object(confirm,'sha',return_value='test'),patch.object(confirm,'tick'):
                confirm.assess(root,r,verify=rows)
            v=inventory.read(root/'verdict.json')
            self.assertEqual(v['claims'],{})
            self.assertIsNone(v['groups']['paired-eligible']['seed_means']['1']['paired_speed']['mean'])
    def test_two_block_fallback(self):
        with TemporaryDirectory() as tmp:
            b=Board(Path(tmp))
            with patch.object(conditional,'Board',return_value=b),patch.object(conditional,'ROOT',Path(tmp)),\
                 patch.object(conditional.screen,'effects',side_effect=[dict(arms=[]),dict(arms=['A','B'])]):
                conditional.run('a','branch-route',dict(block=0))
                conditional.run('b','branch-route',dict(block=1))
            self.assertEqual(inventory.read(Path(tmp)/'route.json')['arms'],['A','B'])
            b.db.close()

    def test_event_coverage(self):
        from .events import fields
        with patch('correction.events.resolve',side_effect=lambda b,r:r):
            for version in ['v1','v2']:
                a=fields(self.book,version)
                self.assertEqual(len(a['fields']),4)
                for g,q in a['fields'].items():
                    self.assertFalse(set(q['references'])-set(q['ids']))
                    if version=='v2':
                        self.assertEqual(q['extended']['line'],2*q['primary']['line'])
                        self.assertEqual(q['extended']['repeats'],2)
