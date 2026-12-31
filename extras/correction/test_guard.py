from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import admission as a,guard as g
from .ledger import Board

class Gates(TestCase):
    def test_wait_reconcile_and_rollback(self):
        with TemporaryDirectory() as tmp,patch.object(g,'HOME',Path(tmp)):
            base=Path(tmp)
            old=Board(base)
            # This connection is never migrated or reopened by the timer.
            old.add('seal/Final','seal',1,dict(stage='Final'))
            timer=Board(base)
            a.install(timer)
            a.arm(timer,'abc')
            old.add('native/eval','native',1,dict(group=dict(split='dev')))
            old.add('native/hold','native',1,dict(group=dict(split='independent')))
            old.add('take/validation','event-collect',1,dict(split='validation'))
            old.add('validate/other','validate',1,{})
            old.add('branch/test','branch-confirm',1,{})
            old.add('events-v2/independent','event-race',1,dict(split='independent'))
            old.add('seal/III','seal',1,dict(stage='III'))
            old.add('report','report-end',1,{})
            old.add('train','fit',1,{},training=True)
            old.add('other','measure',2,{})
            for miss in list(g.GATES)[:7]:
                with patch.object(g,'verify_gate',lambda b,k,c: None if k in g.GATES[miss] else 'abc'):
                    g.evaluate(timer,{},'abc')
                    self.assertEqual([x['id'] for x in old.eligible(80,1)],['native/eval','validate/other','train','other'])
                    self.assertFalse(old.claim('seal/Final'))
            with patch.object(g,'verify_gate',lambda b,k,c:None if k in g.GATES['G9'] else 'abc'):
                self.assertTrue(g.evaluate(timer,{},'abc')['science'])
            self.assertIn('seal/Final',[x['id'] for x in old.eligible(80,1)])
            self.assertFalse(old.claim('report'))
            self.assertFalse(old.claim('seal/III'))
            old.add('confirm/III/new/0','confirm',1,{'stage':'III'})
            self.assertFalse(old.claim('confirm/III/new/0'))
            a.arm(timer)
            timer.db.close()
            timer=Board(base)
            a.install(timer)
            with self.assertRaises(ValueError):a.grant(timer,'abc','bad','bad')
            old.reconcile()
            self.assertFalse(old.claim('seal/Final'))
            self.assertEqual(old.db.execute('SELECT count(*) FROM attempt').fetchone()[0],0)
            self.assertEqual(old.db.execute('SELECT sum(failures) FROM task').fetchone()[0],0)
            old.db.close()
            timer.db.close()

    def test_access_hold_does_not_take_a_lease_or_replace_a_proof(self):
        from . import deploy
        with TemporaryDirectory() as base:
            b=Board(Path(base))
            a.install(b)
            b.add('access/a/0','access',39,{})
            b.add('training','prior',4,{})
            old='audit41/proof/chain-positive'
            new=g.task_name('proof/chain-positive',dict(tasks={'proof/chain-positive':'new'}))
            self.assertNotEqual(old,new)
            b.add(old,'audit41',1,{})
            token=b.claim(old)
            b.add(new,'audit41',2,{},[old])
            deploy.hold_new_access(b,1)
            a.install(b)
            self.assertFalse(b.claim('access/a/0'))
            self.assertFalse(b.claim(new))
            self.assertTrue(b.claim('training'))
            self.assertEqual(b.db.execute('select count(*) from attempt').fetchone()[0],2)
            b.end(token,'done')
            self.assertTrue(b.claim(new))
            b.db.close()
