"""Fault injection against isolated output directories and the original reader."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import app, observe, publication as pub
from .test_isolation import fixture


OLD = '5320a9062d6f9ea78af7aa8aca6eed886157425a'


def forecast(at):
    return dict(at=at, issued_at=at+1, asof=at-1, decisions=0,
                issue_id=f'eta-v3.2-{at}', model_version='eta-v3.2',
                stages=[dict(name='Mandatory package', state='running',
                             eta=900 if at < 600 else 4500)])


def publish(out, at):
    row = forecast(at)
    issue = row['issue_id']
    pub.publish(out, row, '# ' + issue, '<p>' + issue + '</p>', {}, {},
                dict(at=at, state='ok'))


def visible(out):
    return {name: (out / name).read_bytes() for name in pub._FILES}


def history(out):
    return observe.lines(out / 'forecast.jsonl')


def seed(out):
    row = forecast(20)
    del row['issue_id']
    row['model_version'] = 'eta-v3.1.3'
    for name in pub._FILES:
        (out / name).write_text(json.dumps(row) if name == 'latest.json' else '{}')
    pub.append(out / 'forecast.jsonl', row)
    pub.append(out / 'capacity-samples.jsonl', dict(at=19))


def old_reader(out, *, refresh=False):
    """Use the untouched sibling checkout, or the same commit in a fresh clone."""
    repo = Path(__file__).resolve().parents[2]
    old = repo.parent / 'rl-eta-v313'
    with tempfile.TemporaryDirectory() as d:
        if old.is_dir():
            subprocess.run(['git', '--no-optional-locks', '-c', 'core.preloadIndex=false',
                            '-c', 'index.threads=1', 'diff', '--quiet', OLD, '--', 'extras/eta_observer'],
                           check=True, cwd=old)
        else:
            # A regular git checkout may not have the research worktrees.
            old = Path(d)
            files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', OLD,
                                             'extras/eta_observer'], cwd=repo, text=True)
            for name in files.splitlines():
                if name.endswith('.py'):
                    path = old / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(subprocess.check_output(['git', 'show', f'{OLD}:{name}'], cwd=repo))
        script = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from eta_observer import accuracy, app, observe
sys.addaudithook(app.restricted)
out = Path(sys.argv[2])
assert observe.load(out / 'cache.json') is not None
latest = observe.load(out / 'latest.json')
rows = observe.lines(out / 'forecast.jsonl')
assert rows[-1] == latest
if sys.argv[3] == 'refresh':
    app.refresh(out.parent, out, latest['at'] + 300)
    print(json.dumps(observe.load(out / 'latest.json')['model_version']))
    sys.exit()
name = 'Mandatory package'
rows.append(dict(at=1000, asof=900, decisions=0,
                 stages=[dict(name=name, state='complete', actual=900)]))
pooled = accuracy.backtest([], rows)['milestones'][name]
by_version = accuracy.concurrent(rows, [], 1100)['eta-v3.2']['milestones'][name]
print(json.dumps([pooled['n'], pooled['mae_minutes'], by_version['n'], by_version['mae_minutes']]))
"""
        return json.loads(subprocess.check_output(
            [sys.executable, '-I', '-B', '-S', '-c', script, old / 'extras', out,
             'refresh' if refresh else 'scores']))


class Publication(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        seed(self.out)
        self.log = self.out / 'forecast.jsonl'
        self.samples = self.out / 'capacity-samples.jsonl'
        self.prefix = self.log.read_bytes()
        self.sample_bytes = self.samples.read_bytes()

    def tearDown(self):
        self.assertTrue(self.log.read_bytes().startswith(self.prefix))
        self.assertEqual(self.samples.read_bytes(), self.sample_bytes)

    def coherent(self, at, out=None):
        issue = forecast(at)['issue_id']
        for name, data in visible(out or self.out).items():
            if name.endswith('.json'):
                self.assertEqual(json.loads(data)['issue_id'], issue)
            else:
                self.assertIn(issue, data.decode())

    def test_each_write_and_rename_then_restart(self):
        # Exercise every file and directory fsync, every staged replacement,
        # pointer switch and issued marker, including the post-append window.
        for owner, method in ((os, 'fsync'), (Path, 'replace')):
            original = getattr(owner, method)
            for stop in range(1, 50):
                with self.subTest(operation=method, stop=stop), tempfile.TemporaryDirectory() as d:
                    out = Path(d)
                    seed(out)
                    publish(out, 320)
                    before = visible(out)
                    calls = 0

                    def interrupt(*args):
                        nonlocal calls
                        calls += 1
                        if calls == stop:
                            raise OSError('interruption')
                        return original(*args)

                    with patch.object(owner, method, interrupt):
                        try:
                            publish(out, 620)
                        except OSError as exc:
                            self.assertEqual(str(exc), 'interruption')
                        else:
                            break
                    current = json.loads((out / 'latest.json').read_bytes())['at']
                    if current == 320:
                        self.assertEqual(visible(out), before)
                        self.assertEqual(history(out)[-1], forecast(320))
                    else:
                        self.assertEqual(current, 620)
                        self.coherent(620, out)
                    pub.recover(out)
                    self.assertEqual(history(out)[-1], forecast(current))
                    publish(out, 620)
                    publish(out, 620)
                    self.coherent(620, out)
                    self.assertEqual([r['at'] for r in history(out)], [20, 320, 620])
            else:
                self.fail('injection bound too small')

    def test_rollback_after_private_history_append_with_actual_old_reader(self):
        publish(self.out, 320)
        before = visible(self.out)
        prior = self.log.read_bytes()
        # Exit without cleanup in a separate process after the durable private
        # append. Recovery and rollback cannot depend on any in-memory state.
        script = """
import fcntl, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from eta_observer.test_publication32 import app, pub, publish
out = Path(sys.argv[2])
sys.addaudithook(app.restricted)
with (out / '.observer.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pub._switch = lambda out, slot: os._exit(77)
    publish(out, 620)
"""
        extras = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, '-I', '-B', '-S', '-c', script, extras, self.out],
                                timeout=15)
        self.assertEqual(result.returncode, 77)
        pending = self.out / '.eta-a' / 'forecast.pending'
        self.assertEqual(json.loads(pending.read_bytes()), forecast(620))
        self.assertEqual(visible(self.out), before)
        self.assertEqual(self.log.read_bytes(), prior)
        pub.rollback(self.out)
        pub.rollback(self.out)
        self.assertFalse(any((self.out / name).is_symlink() for name in pub._FILES))
        self.assertEqual(visible(self.out), before)
        self.assertEqual(self.log.read_bytes(), prior)
        # An unpublished 60-minute error would change both counts and MAEs.
        self.assertEqual(old_reader(self.out), [2, 0, 1, 0])

    def test_rollback_after_switch_and_torn_public_append_with_old_reader(self):
        publish(self.out, 320)
        original = pub.append

        def torn(path, row):
            if path == self.log:
                with path.open('ab') as f:
                    f.write(b'{"at":620')
                raise OSError('interrupted append')
            original(path, row)

        with patch.object(pub, 'append', torn):
            with self.assertRaises(OSError):
                publish(self.out, 620)
        self.coherent(620)
        self.assertEqual(history(self.out)[-1], forecast(320))
        interrupted = self.log.read_bytes()
        pub.rollback(self.out)
        self.assertTrue(self.log.read_bytes().startswith(interrupted + b'\t#interrupted\n'))
        self.assertEqual(old_reader(self.out), [3, 20, 2, 30])

    def test_restart_after_complete_append_before_issued_marker(self):
        publish(self.out, 320)
        original = pub.append

        def interrupt(path, row):
            original(path, row)
            if path == self.log:
                raise OSError('crash after append')

        with patch.object(pub, 'append', interrupt):
            with self.assertRaises(OSError):
                publish(self.out, 620)
        prior = self.log.read_bytes()
        pub.recover(self.out)
        pub.rollback(self.out)
        self.assertEqual(prior, self.log.read_bytes())
        self.assertEqual(old_reader(self.out), [3, 20, 2, 30])

    def test_interrupted_migration_and_rollback_preserve_each_file(self):
        before = visible(self.out)
        original = Path.replace
        for operation in (pub.migrate, pub.rollback):
            for name in pub._FILES:
                with self.subTest(operation=operation.__name__, name=name):
                    def interrupt(path, dest):
                        if dest == self.out / name:
                            raise OSError('interrupted conversion')
                        return original(path, dest)

                    with patch.object(Path, 'replace', interrupt), self.assertRaises(OSError):
                        operation(self.out)
                    self.assertEqual(visible(self.out), before)
                    pub.recover(self.out)
                    pub.rollback(self.out)
                    self.assertEqual(visible(self.out), before)
                    if operation is pub.rollback:
                        pub.migrate(self.out)
            pub.migrate(self.out)

    def test_bad_stage_and_damaged_active_pending_are_rejected(self):
        publish(self.out, 320)
        before = visible(self.out)
        original = pub.append

        def corrupt(path, row):
            original(path, row)
            (path.parent / 'accuracy.json').write_text('{}')

        with patch.object(pub, 'append', corrupt), self.assertRaises(ValueError):
            publish(self.out, 620)
        self.assertEqual(visible(self.out), before)

        def interrupt(path, row):
            if path == self.log:
                raise OSError('crash before public append')
            original(path, row)

        with patch.object(pub, 'append', interrupt), self.assertRaises(OSError):
            publish(self.out, 620)
        current = pub._active(self.out)
        for name in (*pub._FILES, 'forecast.pending', 'manifest.json'):
            with self.subTest(name=name):
                path = current / name
                saved = path.read_bytes()
                path.write_text('{}')
                with self.assertRaises((ValueError, KeyError)):
                    pub.recover(self.out)
                self.assertEqual(history(self.out)[-1], forecast(320))
                path.write_bytes(saved)
        pub.recover(self.out)
        self.assertEqual(history(self.out)[-1], forecast(620))

    def test_stale_health_retains_identity_and_next_success_recovers(self):
        publish(self.out, 320)
        pub.stale(self.out, 500, 'ValueError')
        self.coherent(320)
        health = json.loads((self.out / 'health.json').read_bytes())
        self.assertEqual((health['state'], health['at'], health['last_success_at']), ('stale', 500, 321))
        publish(self.out, 620)
        self.coherent(620)
        self.assertEqual(json.loads((self.out / 'health.json').read_bytes())['state'], 'ok')

    def test_interrupted_alias_conversion_can_report_stale_and_restart(self):
        with patch.object(pub, '_aliases', side_effect=OSError), self.assertRaises(OSError):
            pub.migrate(self.out)
        pub.stale(self.out, 200, 'OSError')
        self.assertEqual(observe.load(self.out / 'health.json')['state'], 'stale')
        publish(self.out, 320)
        self.coherent(320)

    def test_duplicate_tick_invalid_inputs_recovery_and_real_old_refresh(self):
        # Follow an actual app.refresh through a failed tick and a restart.
        # The previous application must be able to use the resulting cache.
        now = 1798560000
        root = self.out / 'fixture'
        root.mkdir()
        c, _, _ = fixture(root, now)
        out = root / 'rl-eta-observer'
        with patch('time.time', return_value=now+1):
            app.refresh(root, out, now)
            app.refresh(root, out, now+5)
        self.assertEqual(len(history(out)), 1)
        before = visible(out)
        signal = c / 'grant.json'
        grant = signal.read_bytes()
        for damaged in (None, b'{"at":'):
            if damaged is None:
                signal.unlink()
            else:
                signal.write_bytes(damaged)
            with self.assertRaises((ValueError, TypeError, KeyError)):
                app.refresh(root, out, now+300)
            self.assertEqual(visible(out), before)
            self.assertEqual(len(history(out)), 1)
        signal.write_bytes(grant)
        with patch('time.time', return_value=now+301):
            app.refresh(root, out, now+300)
        self.assertEqual(len(history(out)), 2)
        prefix = (out / 'forecast.jsonl').read_bytes()
        pub.rollback(out)
        self.assertEqual(old_reader(out, refresh=True), 'eta-v3.1.3')
        self.assertTrue((out / 'forecast.jsonl').read_bytes().startswith(prefix))
        self.assertEqual(len(history(out)), 3)

    def test_unexpected_links_rejected(self):
        publish(self.out, 320)
        for path in (self.log, self.out / '.eta-current', self.out / 'cache.json',
                     pub._active(self.out) / 'latest.json'):
            with self.subTest(path=path):
                saved = self.out / 'saved'
                path.rename(saved)
                try:
                    path.symlink_to(self.samples)
                    with self.assertRaises(ValueError):
                        publish(self.out, 620)
                finally:
                    path.unlink()
                    saved.rename(path)
        self.coherent(320)
