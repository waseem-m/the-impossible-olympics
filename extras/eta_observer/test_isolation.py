"""Disposable end-to-end fixtures. Never use a production directory in tests."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from . import app, observe, graph, follow


def probe():
    # Test namespace-level denial before adding Python's extra policy.
    path = Path('/input/rl-correction-local')
    assert not (path/'work.sqlite').exists()
    assert not Path('/proc/1').exists()
    assert os.sched_getscheduler(0) == os.SCHED_IDLE
    for name in (path/'status.json',path/'scientific-correction-v2/lineage.json',
                 path/'new',Path('/tool/unexpected'),Path('/tmp-out')):
        try:
            name.write_text('forbidden')
        except OSError as exc:
            assert exc.errno in (errno.EROFS, errno.EACCES)
        else:
            raise AssertionError('namespace permitted a write')
    sys.addaudithook(app.restricted)
    for event,args in [('sqlite3.connect',()),('subprocess.Popen',()),('socket.__new__',()),
                       ('open',('/input/something.pt',None,os.O_RDONLY))]:
        try:
            app.restricted(event,args)
        except PermissionError:
            continue
        raise AssertionError(event)
    Path('/output/probe').write_text('ok')


def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data))


def fixture(w,now):
    c = w/'rl-correction-local'
    v = c/observe.VERSION
    a = w/'rl-presentation-local'
    (w/'.fixture').touch()
    (w/'rl-eta-observer').mkdir(mode=0o700)
    runs = {f'generic/{i}':dict(kind='wide',rank=44,ages=[3145728],requires=[]) for i in range(216)}
    write(v/'lineage.json',dict(summary=dict(decisions=graph.CORE),runs=runs))
    (c/'work.sqlite').write_text('sentinel')
    write(c/'grant.json',dict(at=now,critic_requested=0,corrected=21,visual=0,generic=0,healthy=True))
    gates = dict(at=now,passed=[f'G{i}' for i in range(1,11)],delivery='ok',matrix='m',science='s',pending=[])
    write(c/'r41/status41.json',gates)
    write(c/'r41/publication-intent.json',dict(build='a'*64,branch='study',head='b'*40))
    total = graph.CORE
    expected = dict.fromkeys([*graph.STUDIES,'all'],now+24*3600)
    snap = dict(at=now,version=observe.VERSION,expected=expected,slower=expected,
                phase='normal',blocked=[],health=True,measurements=0,grant=dict(corrected=21),
                decisions=total-216*3145728-69*graph.START,total=total,learned_rivals_done=98304,
                done=dict(living=[1,1],reset=[1,1],upstream=[0,216*3145728]),
                empirical_task_seconds=graph.TIMES,
                workload={k:dict(sealed=False) for k in graph.STUDIES},
                training_rates=[900,1200],worker_seconds={})
    write(c/'status.json',snap)
    write(a/'status.json',dict(at=now,blocks={},supplement='0 of 36,288 races committed.'))
    return c,v,a


class Isolation(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix='eta-fixture.',dir='/tmp')
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.out = self.root/'rl-eta-observer'
        self.c,self.v,self.a = fixture(self.root,time.time())

    def launch(self, arg):
        return subprocess.run(['bash',str(Path(__file__).with_name('observe.sh')),arg,str(self.root)],
                              check=True,timeout=30)

    def test_kernel_and_observer(self):
        self.launch('probe')
        self.assertEqual((self.out/'probe').read_text(),'ok')
        # Fixture must still work on hosts after the event.
        self.launch('fixture')
        row = observe.load(self.out/'latest.json')
        self.assertEqual(len(row['scenarios']),5)
        self.assertIn('Mandatory package',(self.out/'index.html').read_text())
        self.assertLess(observe.load(self.out/'health.json')['cpu_seconds'],1.)
        self.assertLess(observe.load(self.out/'health.json')['max_rss_kib'],192*1024)
        self.assertEqual((self.c/'work.sqlite').read_text(),'sentinel')
        self.launch('fixture')
        self.assertEqual(len(observe.lines(self.out/'forecast.jsonl')),1)

    def test_sampler_observes_atomic_replacements_and_never_issues(self):
        def replace(path,data):
            tmp=path.with_suffix('.new')
            write(tmp,data)
            tmp.replace(path)
        status=self.a/'execution-v2/status.json'
        for n in (15,6,0):
            now=time.time()
            replace(self.c/'grant.json',dict(at=now,pid=9,epoch='same',corrected=6,supplementary=n))
            replace(status,dict(at=now,owner=[9],epoch='same',active=n,residual=15))
            self.launch('fixture-sample')
            self.assertFalse((self.out/'forecast.jsonl').exists())
            self.assertFalse((self.out/'cache.json').exists())
        self.assertEqual([r['workers'] for r in observe.lines(self.out/'capacity-samples.jsonl')],[15,6,0])

    def test_history_torn_append(self):
        f = self.out/'forecast.jsonl'
        app.append(f,dict(at=1))
        with f.open('ab') as target:
            target.write(b'{"at":')
        self.assertEqual(observe.lines(f),[dict(at=1)])
        app.append(f,dict(at=2))
        self.assertEqual(observe.lines(f),[dict(at=1),dict(at=2)])

    def test_symlink_and_large_file(self):
        path = self.out/'input.json'
        path.symlink_to(self.c/'status.json')
        with self.assertRaises(ValueError):
            observe.load(path)
        with self.assertRaises(ValueError):
            observe.load(self.c/'status.json',limit=32)

    def test_missing_signal_does_not_invent_progress(self):
        (self.c/'grant.json').unlink()
        with self.assertRaises((KeyError,TypeError,ValueError)):
            app.refresh(self.root,self.out,time.time())
        self.assertFalse((self.out/'forecast.jsonl').exists())

    def test_real_lock_skip(self):
        import fcntl
        with (self.out/'.observer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.launch('fixture')
        self.assertFalse((self.out/'latest.json').exists())
