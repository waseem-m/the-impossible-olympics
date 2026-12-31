from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from . import contracts as c,graph,studies,inventory
from .ledger import Board,atomic
from .provenance import checksum
from finish_line import data
from critic_study import core

class Release(TestCase):
    def test_manifest(self):
        book=inventory.plans()
        with TemporaryDirectory() as tmp:
            db=Board(Path(tmp))
            with db.transaction():
                graph.initial(db,book)
                graph.initial(db,book)
            self.assertEqual(db.db.execute('SELECT DISTINCT dep FROM needs WHERE dep NOT IN (SELECT id FROM task)').fetchall(),[])
            self.assertEqual(len(book['reuse']),6)
            self.assertEqual(sum(x['decisions'] for x in book['tier'].values()),9*98304)
            db.db.close()

    def test_authentic_score_through_verifier(self):
        old=inventory.read(inventory.F/'training/Fast-B-speed0.1-gae0.995-kl0/209101/job.json')['parent']
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            cases=data.panel('dev',2)
            # Two genuine starts without needing to use any confirmation scenario.
            with patch.object(data,'panel',return_value=[cases[0],cases[-1]]):
                data.evaluate(path,'dev',2,'probe',old)
                rows=core.verify_rows(path,'dev',2,'probe',old)
                self.assertEqual(len(rows),2)
                q=data.receipt(path,'dev',2,'probe')
                packet=inventory.read(q)
                packet['rows'][0]['prefix']=9
                atomic(q,packet)
                with self.assertRaises(ValueError):core.verify_rows(path,'dev',2,'probe',old)
                atomic(q.with_suffix('.proof'),dict(sha=checksum(q)))
                with self.assertRaises(ValueError):core.verify_rows(path,'dev',2,'probe',old)

    def test_critic_recipes(self):
        book=inventory.plans()
        for p,w,s in c.RUNS+c.NEW:
            original=book['final'][c.crit(p,64,s)[0]+'/'+str(s)]['job']
            with patch.object(studies,'info',return_value=original['parent']):
                j=studies.spec(book,*c.crit(p,w,s))
            self.assertEqual(j['cfg']['critic'],w)
            self.assertEqual(dict(j,cfg=dict(j['cfg'],critic=64)),original)
