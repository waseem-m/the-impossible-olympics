"""Laptop worker sharing. Only the generic dispatcher and SD coordinator use this gate."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time

# Both coordinators read the same deployment setting before creating their pools.
LIMIT = int(os.environ.get("OLYMPICS_WORKER_LIMIT", "20"))
if LIMIT not in (20, 21):
    raise ValueError("Unsupported combined Olympics worker limit")
LEGACY_SD = 16


def generation(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


class Gate:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.request = self.root/"sd-demand.json"
        self.finished = self.root/"sd-finished"
        self.generic_cgroup = self.root/"generic-cgroup"
        self.owner = (os.getpid(), generation(os.getpid()))

    @contextmanager
    def lock(self):
        with (self.root/"lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def demand(self):
        if self.finished.exists():
            return 0
        if self.request.is_file():
            pid, started, count = json.loads(self.request.read_text())
            if generation(pid) == started:
                return count
        # Safe during the rollout and while the SD service is restarting.
        return LEGACY_SD

    def begin(self):
        with self.lock():
            self.finished.unlink(missing_ok=True)
            self.request.write_text(json.dumps([*self.owner,0]))

    def finish(self):
        with self.lock():
            self.finished.touch()

    def workers(self):
        if not self.generic_cgroup.is_file():
            return 0
        group = Path(self.generic_cgroup.read_text().strip())
        try:
            pids = (group/"cgroup.procs").read_text().split()
        except FileNotFoundError:
            return 0
        count = 0
        for pid in pids:
            try:
                args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except (FileNotFoundError, ProcessLookupError):
                continue
            count += any(arg in (b"hpo.fit", b"hpo.score") for arg in args)
        return count

    def claim(self, count):
        assert 0 <= count <= LIMIT
        with self.lock():
            self.request.write_text(json.dumps([*self.owner,count]))
        if not count:
            return
        while True:
            with self.lock():
                generic=self.workers()
                if generic + count <= LIMIT:
                    tmp=self.root/"sd-granted.tmp"
                    tmp.write_text(json.dumps(dict(sd=count,generic=generic,at=time.time())))
                    tmp.replace(self.root/"sd-granted.json")
                    return
            time.sleep(.5)


class PriorityPool:
    def __init__(self, pool, gate, limit):
        self.pool, self.gate, self.limit = pool, gate, limit
        self.active = set()
        self.reserved = 0

    def plan(self, count):
        self.active = {f for f in self.active if not f.done()}
        demand = min(self.limit,max(count,len(self.active)))
        if demand != self.reserved or not self.gate.request.exists():
            self.gate.claim(demand)
            self.reserved = demand

    def submit(self, fn, *args):
        self.active = {f for f in self.active if not f.done()}
        self.plan(max(self.reserved,len(self.active)+1))
        future = self.pool.submit(fn,*args)
        self.active.add(future)
        return future
