"""Linux admission-fence tests. Only private child processes receive signals."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import activation as ops, leases


# Invoke the actual watch CLI, overriding its workspace and manager lookup only.
# The first successful lookup lets the observer send SIGSTOP. The next lookup
# then fails, so we can check the fence even after the signal has taken effect.
OBSERVER = """
from pathlib import Path
import json, os, subprocess, sys, time
from presentation_evidence import activation as ops

ops.WORKSPACE=base=Path(sys.argv.pop(1))
owner=json.loads(sys.argv[2])
sleep=time.sleep
ops.time.sleep=lambda d:sleep(min(d,.01))
calls=0
def lookup(*args):
    global calls
    calls+=1
    if calls==1: raise subprocess.CalledProcessError(1,args)
    if calls==2: raise subprocess.TimeoutExpired(args,timeout=30)
    if calls==3: return "bad-pid"
    if calls==4: return "0"
    if not (base/"allow").exists():
        (base/"mismatch").touch()
        return str(os.getpid())
    if (base/"signal").exists() and not (base/"release").exists():
        (base/"post-stop").touch()
        raise OSError("manager unavailable")
    return str(owner[0])

notify=ops.notify
def checked(target,sig):
    assert target==owner and sig==ops.signal.SIGSTOP and (base/"allow").exists()
    notify(target,sig)
    (base/"signal").touch()
ops.notify=checked
ops.ctl=lookup
ops.main()
"""

DISPATCHER = """
from pathlib import Path
import fcntl, sys
with Path(sys.argv[1]).open("rb") as lock:
    Path("waiting").touch()
    fcntl.flock(lock,fcntl.LOCK_EX)
    Path("refilled").touch()
"""


class WatchdogTests(unittest.TestCase):
    def test_watchdog_retains_flock_on_lookup_failure(self):
        for marker in ("drain.json","retired.json"):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as temp:
                self.exercise(Path(temp),marker)

    def exercise(self,work,marker):
        root=leases.directory(work)
        root.mkdir(parents=True)
        (root/marker).touch()
        lock=work/"rl-distill-hpo-local/capacity/lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        with lock.open("rb") as fence, lock.open("rb") as probe:
            fcntl.flock(fence,fcntl.LOCK_EX)
            dispatcher=subprocess.Popen([sys.executable,"-B","-c",DISPATCHER,str(lock)],cwd=work)
            observer=None
            try:
                ops.await_true(lambda:(work/"waiting").exists(),5)
                owner=leases.identity(dispatcher.pid)
                fd=fence.fileno()
                observer=subprocess.Popen([sys.executable,"-B","-c",OBSERVER,
                    str(work),"watch",json.dumps(owner),str(fd)],pass_fds=(fd,),
                    cwd=Path(__file__).resolve().parents[1],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
                self.assertEqual(observer.stdout.readline(),b"ready\n")
                # The caller disappears, leaving the watchdog the sole holder.
                fence.close()
                observer.stdin.close()
                for phase in ("mismatch","post-stop"):
                    ops.await_true(lambda:(work/phase).exists() or observer.poll() is not None,5)
                    self.assertIsNone(observer.poll())
                    self.assertFalse((work/"refilled").exists())
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    self.assertEqual(ops.stopped(owner),phase=="post-stop")
                    (work/("allow" if phase=="mismatch" else "release")).touch()
                self.assertEqual(observer.wait(timeout=5),0)
                self.assertTrue(ops.stopped(owner))
                fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertFalse((work/"refilled").exists())
            finally:
                if observer is not None:
                    if observer.poll() is None:
                        observer.kill()
                    observer.wait(timeout=5)
                    observer.stdin.close()
                    observer.stdout.close()
                if dispatcher.poll() is None:
                    dispatcher.kill()
                dispatcher.wait(timeout=5)

    def test_watchdog_requires_pinned_owner(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(ops,"notify") as notify:
            who=leases.identity(os.getpid())
            stale=[who[0],"recycled",who[2]]
            transfer=lambda:self.fail("unexpected transfer")
            with patch.object(ops,"service_owner",return_value=stale):
                self.assertFalse(ops.guard_exit(Path(temp),who,transfer))
            with patch.object(ops,"service_owner",return_value=who):
                self.assertTrue(ops.guard_exit(Path(temp),stale,transfer))
            notify.assert_not_called()
