"""A change to the decision must break reopening, even when the route stays the same."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from unittest import TestCase
from . import studies as s, contracts as c, evidence as e, baselines,graph
from .ledger import Board,atomic
from .provenance import checksum,digest
from .inventory import read

class Seal(TestCase):
    def test_routes(self):
        for origin in ('dev','dev-fixture'):
            for choice in ([],['Fast',128]):
                with self.subTest(origin=origin,choice=choice):
                    self.probe(origin,choice)

    def probe(self,origin,choice):
        with TemporaryDirectory() as td,ExitStack() as stack:
            def stub(obj,key,value):
                stack.enter_context(patch.object(obj,key,value))
            out=Path(td)
            stub(s,'OUT',out)
            stub(s,'ROOT',out/'common')
            s.freeze(out/'protocol.json',{'test_only':True})
            path=s.ROOT/'extension.json'
            original=dict(source=origin,extend=choice,choices={'demo':1})
            s.freeze(path,original)
            prev=s.work('Final')/'complete.json'
            s.freeze(prev,{})
            s.freeze(s.work('Final')/'confirmation-lock.json',dict(records={},identities={}))
            for obj,name,value in [
                (c,'validate_previous',lambda *a:[]),
                (e,'validation',lambda stage:{}),(e,'design',lambda *a:None),
                (s.selection,'stats',lambda root,split,ids:dict.fromkeys(ids)),
                (c,'width_selection',lambda *a:dict(methods={},nominees={},deployment={})),
                (baselines,'comparators',lambda *a:{}),(s,'info',lambda i:{'checksum':i}),
                (s,'valid_source',lambda r:None),(e,'valid_source',lambda r:None),
                (s.data,'identity',lambda r:r['checksum'])]:
                stub(obj,name,value)
            old=s.sealed
            stub(s,'sealed',lambda stage:{} if stage=='Final' else old(stage))
            first=s.seal('I')
            meta=read(s.work('I')/'extension.json')
            self.assertEqual(meta,dict(original,source_tag=origin,source=checksum(path),predecessor=checksum(prev)))
            for _ in range(2):self.assertEqual(s.seal('I'),first)
            atomic(path,dict(original,choices={'demo':2}))
            with self.assertRaisesRegex(ValueError,'I decision'):s.seal('I')

    def test_lock_once(self):
        with TemporaryDirectory() as td:
            board=Board(Path(td))
            lock=dict(records={str(i):{} for i in range(178)})
            h=digest(lock)
            with patch.object(graph,'digest',side_effect=AssertionError),board.transaction():
                graph.confirmation(board,'II',lock,h)
            for i in range(178):
                for k in range(3):
                    board.add(f'confirm/II/{i}/{k}','confirm',4,dict(stage='II',i=str(i),block=k,seal=h),['seal/II'])
            board.add('complete/II','complete',2,dict(stage='II'),[f'confirm/II/{i}/{k}' for i in range(178) for k in range(3)])
            self.assertEqual(board.db.execute('select count(*) from task').fetchone()[0],535)
            board.db.close()
