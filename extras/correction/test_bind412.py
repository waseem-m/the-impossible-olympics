from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from . import guard
from .ledger import atomic
from .provenance import checksum

class Isolation(TestCase):
    def test_launch_and_result_are_independent_of_completion_time(self):
        with TemporaryDirectory() as t:
            home=Path(t)
            files={f'correction/{x}.py':x for x in
                   ('studies','presentation','checks','provenance','guard','release','worker','test_integrity')}
            cfg=dict(head='earlier',files=files)
            current=home/'active.json'
            atomic(current,cfg)
            launch=checksum(current)
            atomic(home/'builds'/(launch+'.json'),cfg)
            result=dict(launch=launch,head='earlier',name='unit-integrity',dependencies=list(files))
            for k in ('studies','presentation','test_integrity'):
                next_cfg=dict(head='new',files={**files,f'correction/{k}.py':'changed'})
                atomic(current,next_cfg)
                with self.assertRaises(ValueError):guard.verify_launch(result,next_cfg,home)
                self.assertTrue(guard.verify_launch(result,cfg,home))
            self.assertTrue(guard.verify_launch(result,dict(head='new',files={**files,'other':'new'}),home))
            with self.assertRaises(ValueError):guard.verify_launch(dict(result,head='new'),cfg,home)
            atomic(home/'builds'/(launch+'.json'),next_cfg)
            with self.assertRaises(ValueError):guard.verify_launch(result,cfg,home)
