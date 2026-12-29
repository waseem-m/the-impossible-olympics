"""Real entry points in a disposable sibling layout. No host manager calls."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from . import app, publication
from .test_isolation import fixture


class Entry(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        fixture(self.root,time.time())
        self.out=self.root/'rl-eta-observer'
        self.code=self.root/'candidate/extras/eta_observer'
        shutil.copytree(Path(__file__).parent,self.code,ignore=shutil.ignore_patterns('__pycache__'))
        self.live=self.code/'observe.sh'
        for path in (self.live,self.code/'timer.sh'):
            script=path.read_text().replace('systemctl ','fake_systemctl ').replace('systemd-run ','fake_run ')
            # The manager cannot be contacted even if a guard fails.
            self.assertNotIn(' systemctl ',script)
            self.assertNotIn('systemd-run',script)
            path.write_text("""fake_systemctl() {
    case "$2" in
        show)
            [[ $3 == "$TEST_UNIT.service" ]] || return 1
            echo "MainPID=${TEST_PID:-$$}"
            echo "InvocationID=$TEST_ID" ;;
        list-units) echo "$TEST_TIMER" ;;
        *) return 89 ;;
    esac
}
fake_run() { exit 99; }
"""+script)
        self.valid=dict(INVOCATION_ID='d'*32,TEST_ID='d'*32,TEST_UNIT='olympics-eta-observer-v321',
                        TEST_TIMER='olympics-eta-observer-v321.timer')

    def call(self,*args,timer=False,**env):
        path=self.code/'timer.sh' if timer else self.live
        return subprocess.run(['/bin/bash',str(path),*args],cwd=self.root,capture_output=True,
                              env={'PATH':'/usr/bin:/bin',**env},timeout=30)

    def test_live_entry_rejects_unmanaged_and_forged_calls_before_output(self):
        for args in ((),('observe',),('cycle',),('migrate',),('rollback',),('restore-current',),
                     ('preflight-legacy',),('shadow',),('fixture',str(self.root))):
            with self.subTest(args=args):
                self.assertIn(self.call(*args,ETA_HANDOFF='operator-approved').returncode,(64,66))
        for forged in (dict(TEST_PID='1'),dict(TEST_ID='1'*32),dict(TEST_TIMER=''),
                       dict(TEST_TIMER='olympics-eta-observer-v313.timer'),dict(TEST_UNIT='wrong')):
            self.assertNotEqual(self.call('cycle',**dict(self.valid,**forged)).returncode,0)
        for mode in ('observe','migrate','rollback','preflight-legacy','restore-current'):
            unit=self.valid['TEST_UNIT']+'-'+('check' if mode=='observe' else mode)
            self.assertEqual(self.call(mode,**dict(self.valid,TEST_UNIT=unit)).returncode,64)
        for action in ('start','stop','once','migrate','rollback','preflight-current'):
            self.assertEqual(self.call(action,timer=True,ETA_HANDOFF='operator-approved').returncode,64)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_real_cycle_requires_prior_migration_even_with_valid_identity(self):
        now=time.time()
        app.refresh(self.root,self.out,now)
        publication.rollback(self.out)
        def snapshot():
            return {p.name:p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        before=snapshot()
        # A verified service identity alone cannot bootstrap a live tree.
        rc=self.call('cycle',**self.valid)
        self.assertNotEqual(rc.returncode,0)
        self.assertIn(b'approved observer handoff',rc.stderr)
        self.assertEqual(snapshot(),before)
        publication.migrate(self.out)
        rc=self.call('cycle',**self.valid)
        self.assertEqual(rc.returncode,0,rc.stderr)
        self.assertTrue((self.out/'latest.json').is_symlink())
        self.assertTrue((self.out/'capacity-samples.jsonl').is_file())
        self.assertEqual((self.out/'forecast.jsonl').read_bytes(),before['forecast.jsonl'])

    def test_torn_or_unsafe_baseline_never_changes_during_preflight(self):
        now=time.time()
        publication.append(self.out/'capacity-samples.jsonl',dict(at=now))
        app.refresh(self.root,self.out,now)
        publication.rollback(self.out)
        app.check_transfer(self.out,'legacy')
        paths=[self.out/name for name in (*publication.VIEWS,'health.json','forecast.jsonl',
                                          'capacity-samples.jsonl')]
        original={p:p.read_bytes() for p in paths}
        for p in paths:
            with self.subTest(file=p.name):
                save=p.with_suffix('.backup')
                p.rename(save)
                with self.assertRaises((ValueError,FileNotFoundError)):
                    app.check_transfer(self.out,'legacy')
                save.rename(p)
        for name in ('.eta-a','.eta-b'):
            slot=self.out/name
            slot.rename(self.out/'save')
            slot.symlink_to('save')
            with self.assertRaises(ValueError):
                app.check_transfer(self.out,'legacy')
            slot.unlink()
            (self.out/'save').rename(slot)
        self.assertEqual(original,{p:p.read_bytes() for p in paths})

    def test_preflight_does_not_commit_pending_publication(self):
        from unittest.mock import patch
        now=time.time()
        publication.append(self.out/'capacity-samples.jsonl',dict(at=now))
        app.refresh(self.root,self.out,now)
        before=(self.out/'forecast.jsonl').read_bytes()
        with patch.object(publication,'_finish',side_effect=lambda out,slot:
                self.interrupt_if_pending(slot)), patch('time.time',return_value=now+300):
            with self.assertRaises(InterruptedError):
                app.refresh(self.root,self.out,now+300)
        app.check_transfer(self.out,'current')
        self.assertEqual((self.out/'forecast.jsonl').read_bytes(),before)
        publication.rollback(self.out)
        rows=(self.out/'forecast.jsonl').read_bytes().splitlines()
        self.assertEqual(len(rows),2)
        self.assertEqual(json.loads(rows[-1]),json.loads((self.out/'latest.json').read_text()))

    @staticmethod
    def interrupt_if_pending(slot):
        if (slot/'forecast.pending').exists():
            raise InterruptedError()
