"""Share the existing generic dispatch lock. The service cgroup owns every child."""
import json
import os
from pathlib import Path
import sys
import time
from fixed_race.worker_capacity import Gate, generation, LIMIT


class Lease(Gate):
    def __init__(self, root=None):
        super().__init__(root or os.environ['OLYMPICS_CAPACITY_DIR'])
        self.lease = self.root/'final-owner.json'

    def publish(self, path, value):
        tmp = path.with_suffix('.pending')
        tmp.write_text(json.dumps(value))
        tmp.replace(path)

    def begin(self):
        with self.lock():
            if not self.finished.exists():
                raise RuntimeError('Another coordinator owns the worker gate')
            self.publish(self.lease, self.owner)
            self.publish(self.request, [*self.owner, 0])
            self.finished.unlink()

    def claim(self, count):
        assert 0 <= count <= LIMIT
        deadline = time.monotonic()+600
        while True:
            with self.lock():
                if self.finished.exists() or json.loads(self.request.read_text())[:2]!=list(self.owner):
                    raise RuntimeError('Lease lost')
                self.publish(self.request, [*self.owner,count])
                n = self.workers()
                if n+count <= LIMIT:
                    self.publish(self.root/'final-grant.json',dict(at=time.time(),final=count,generic=n))
                    return
            if time.monotonic()>deadline:
                raise TimeoutError('Generic workers failed to drain')
            time.sleep(.5)

    def release(self, post_stop=False):
        # ExecStopPost runs only after systemd drains/kills all processes in this unit.
        with self.lock():
            if not self.lease.exists():
                return
            owner = json.loads(self.lease.read_text())
            if post_stop:
                if generation(owner[0]) == owner[1]:
                    return
            elif owner!=list(self.owner):
                return
            if self.request.exists() and json.loads(self.request.read_text())[:2]==owner:
                self.finished.touch()
            self.lease.unlink()


if __name__=='__main__':
    gate=Lease()
    if sys.argv[1]=='release':
        gate.release(post_stop=True)
    else:
        import runpy
        gate.begin()
        try:
            gate.claim(1)
            sys.argv=sys.argv[1:]
            runpy.run_module(sys.argv[0],run_name='__main__')
        finally:
            gate.release()
