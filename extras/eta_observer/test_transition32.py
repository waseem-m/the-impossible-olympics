"""Never touch the user manager. Exercise script logic with a fake manager."""
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class Transition(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=w=Path(root.name)
        self.live=w/'rl-eta-observer'
        self.live.mkdir(mode=0o700)
        self.timer=w/'timer'
        self.timer.write_text('olympics-eta-observer-v313.timer')
        self.record=w/'events'
        self.service=w/'service'
        self.old=w/'rl-eta-v313/extras/eta_observer'
        self.new=w/'rl-eta-v32/extras/eta_observer'
        for directory,version in ((self.old,'v313'),(self.new,'v32')):
            directory.mkdir(parents=True)
            unit=directory/'timer.sh'
            unit.write_text("""#!/bin/bash
set -eu
echo "$1 VERSION" >> events
case "$1" in
  stop) : >timer; if test -f race; then echo finishing > service; fi ;;
  migrate|rollback) test ! -s service && test ! -s timer && test ! -f fail ;;
  start) test ! -s service && test ! -s timer; echo olympics-eta-observer-VERSION.timer >timer ;;
esac
""".replace('VERSION',version))
            unit.chmod(0o700)
        script=Path(__file__).with_name('handoff.sh').read_text()
        # Translate all system manager and Git calls before running any shell.
        script=script.replace('systemctl ','fake_manager ').replace('git ','fake_git ')
        self.assertNotIn('systemctl',script)
        self.script=self.new/'handoff.sh'
        self.script.write_text("""fake_manager() {
  if test -f unavailable; then return 1; fi
  case "$*" in
    *.timer) cat timer ;;
    *.service) cat service 2>/dev/null || true ;;
    *) exit 85 ;;
  esac
}
fake_git() { echo 5320a9062d6f9ea78af7aa8aca6eed886157425a; }
sleep() { echo wait >> events; : >service; }
""" +script)

    def invoke(self,*args):
        return subprocess.run(['/bin/bash',str(self.script),*args],cwd=self.root,
                              capture_output=True,timeout=3).returncode

    def test_approval_busy_lookup_and_transition_lock(self):
        self.assertNotEqual(self.invoke('activate'),0)
        self.service.write_text('active')
        self.assertEqual(self.invoke('activate','--approved'),75)
        self.service.unlink()
        with (self.live/'.transition.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            self.assertEqual(self.invoke('activate','--approved'),75)
        (self.root/'unavailable').touch()
        self.assertNotEqual(self.invoke('activate','--approved'),0)
        self.assertFalse(self.record.exists())

    def test_tick_racing_stop_is_drained_both_directions(self):
        (self.root/'race').touch()
        self.assertEqual(self.invoke('activate','--approved'),0)
        self.assertEqual(self.invoke('rollback','--approved'),0)
        self.assertEqual(self.record.read_text().splitlines(),
            ['stop v313','wait','migrate v32','start v32',
             'stop v32','wait','rollback v32','start v313'])

    def test_failed_conversion_prevents_start_and_reconciles(self):
        failure=self.root/'fail'
        failure.touch()
        self.assertNotEqual(self.invoke('activate','--approved'),0)
        self.assertFalse(self.timer.read_text())
        self.assertNotIn('start',self.record.read_text())
        failure.unlink()
        self.assertEqual(self.invoke('rollback','--approved'),0)
        self.assertEqual(self.timer.read_text().strip(),'olympics-eta-observer-v313.timer')


class NamespaceConversion(unittest.TestCase):
    def test_fixtures_under_reader_lock(self):
        from .test_isolation import fixture
        import time
        with tempfile.TemporaryDirectory(prefix='eta-fixture.',dir='/tmp') as temp:
            root=Path(temp)
            fixture(root,time.time())
            out=root/'rl-eta-observer'
            def run(mode):
                return subprocess.run(['bash',str(Path(__file__).with_name('observe.sh')),
                                        mode,temp],capture_output=True,timeout=30)
            self.assertEqual(run('fixture').returncode,0)
            self.assertEqual(run('fixture-rollback').returncode,0)
            before={name:(out/name).read_bytes() for name in
                ('latest.json','STATUS.md','index.html','health.json','accuracy.json',
                 'cache.json','forecast.jsonl','capacity-samples.jsonl')}
            with (out/'.observer.lock').open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                self.assertNotEqual(run('fixture-migrate').returncode,0)
            self.assertFalse((out/'latest.json').is_symlink())
            ts=(out/'health.json').stat().st_mtime_ns
            os.utime(out/'health.json',ns=(ts+1000000,ts+1000000))
            self.assertEqual(run('fixture-migrate').returncode,0)
            self.assertTrue((out/'latest.json').is_symlink())
            self.assertEqual(run('fixture-rollback').returncode,0)
            self.assertEqual(before,{k:(out/k).read_bytes() for k in before})
            self.assertFalse((out/'latest.json').is_symlink())
            # Rollback materializes new ordinary files with fresh timestamps.
            ts=(out/'health.json').stat().st_mtime_ns
            os.utime(out/'STATUS.md',ns=(ts+2000000,ts+2000000))
            self.assertNotEqual(run('fixture-migrate').returncode,0)
