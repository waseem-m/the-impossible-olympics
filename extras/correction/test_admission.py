import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from . import admission as a
from .ledger import Board,atomic
from .provenance import checksum

class RunningScheduler(unittest.TestCase):
    def test_preclaim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            scheduler=Board(root)
            scheduler.add('seal/Final','seal',1,dict(stage='Final'))
            cached=scheduler.eligible(21,1)
            b=Board(root)
            a.install(b)
            self.assertFalse(scheduler.claim(cached[0]['id']))
            for stage in ['I','II','III']:
                scheduler.add('seal/'+stage,'seal',1,dict(stage=stage))
            scheduler.add('confirm/III/p/0','confirm',1,dict(stage='III'))
            scheduler.add('run','fit',1,{},training=True)
            scheduler.add('score','measure',1,{})
            scheduler.add('review/package','report-end',1,{})
            self.assertEqual([r['id'] for r in scheduler.eligible(21,1)],['run','score'])
            for k in ('run','score'):
                token=scheduler.claim(k);self.assertTrue(token)
                scheduler.end(token,'done')
            scheduler.db.close()
            scheduler=Board(root)
            with patch.dict(a.PREVIOUS,III=root):
                a.change(b,'science','valid-test')
                for _ in range(6):
                    self.assertIsNone(a.sync_matrix(b))
                    self.assertIsNone(scheduler.claim('seal/III'))
                    self.assertEqual(len(scheduler.eligible(21,1)),3)
                self.assertEqual(scheduler.db.execute('select count(*) from attempt').fetchone()[0],2)
                self.assertEqual(scheduler.db.execute('select sum(failures) from task').fetchone()[0],0)
                atomic(root/'complete.json',dict(hashes={},rungs={}))
                with self.assertRaises(ValueError):a.sync_matrix(b)
                hashes={};rungs={}
                for key in 'protocol parity extension selection confirmation-lock confirmed-receipts verdict interactions publication/final'.split():
                    f=root/(key+'.json');atomic(f,{});hashes[key]=checksum(f)
                for age in a.GRID:
                    f=root/'rungs'/f'{age}.json';atomic(f,{});rungs[str(age)]=checksum(f)
                atomic(root/'complete.json',dict(hashes=hashes,rungs=rungs))
                a.sync_matrix(b)
                self.assertEqual(len(scheduler.eligible(21,1)),5)
                t=scheduler.claim('seal/III')
                self.assertTrue(t);self.assertFalse(b.claim('seal/III'))
                a.change(b,'science',None)
                scheduler.end(t,'yield')
                a.install(b)
                self.assertFalse(scheduler.eligible(21,1))
                self.assertFalse(scheduler.claim('seal/III'))
                self.assertEqual(scheduler.db.execute('select sum(failures) from task').fetchone()[0],0)
            b.db.close();scheduler.db.close()
