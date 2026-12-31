"""One foreground race, advanced only in response to an active client."""

import json
import os
import secrets
import select
import subprocess
import sys
import time

from . import engine
from .catalog import HERE, ROOT, check, dump


class Pipe:
    """An isolated import path preserves the original rival's source receipts."""

    def __init__(self):
        src = ROOT / "rival-dev/extras"
        paths = [src, src / "core", src / "live", src / "vendor", HERE.parent]
        self.child = subprocess.Popen(
            [sys.executable, "-B", "-m", "stadium.challenge"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=src,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths))),
        )
        try:
            check(self.receive()["ready"], "Rival unavailable")
        except Exception:
            self.close()
            raise

    def receive(self):
        check(select.select([self.child.stdout], [], [], 12)[0], "Rival took too long")
        line = self.child.stdout.readline()
        check(line, "Rival engine unavailable")
        out = json.loads(line)
        if "error" in out:
            raise ValueError(out["error"])
        return out

    def ask(self, **kw):
        self.child.stdin.write(dump(kw) + b"\n")
        self.child.stdin.flush()
        return self.receive()

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.child.stdout.close()


def course(spec):
    return engine.ticket(
        spec["body"], spec["sport"], spec["length"], spec["tier"], spec["index"], spec.get("edit")
    )


class Session:
    pipe = None
    token = None
    rival = False

    def __init__(self, data, research=False):
        self.data = data
        self.research = research
        self.lanes = []

    def stop(self):
        for lane in self.lanes:
            lane.close()
        self.lanes.clear()
        if self.rival and self.pipe:
            self.pipe.close()
            self.pipe = None
        self.rival = False
        self.token = None

    def start(self, spec):
        falls = spec.get("fall_detection", True)
        check(type(falls) is bool, "Invalid fall detection setting")
        check(falls or spec["mode"] == "live", "Fall detection is fixed in Beat the Rival")
        self.stop()
        try:
            self.rival = spec["mode"] == "rival"
            if self.rival:
                self.pipe = Pipe()
                self.card = dict(key=spec["key"], runner=spec["runner"], seed=spec["seed"])
                self.c = dict(body="biped", sport="rival", cap=20)
                self.frame = self.pipe.ask(**self.card)
                self.period = 20  # Original game input grid (10 MuJoCo samples)
            else:
                self.c = c = dict(course(spec), fall_detection=falls)
                ids = spec["ids"]
                check(isinstance(ids, list) and 1 <= len(ids) <= 3, "Choose one to three athletes")
                lane = engine.Runner if c["sport"] == "running" else engine.Jumper
                for k in ids:
                    a = self.data["roster"][k]
                    check(
                        (self.research or not a["archive"])
                        and a["event"] == c["body"] + "-" + c["sport"],
                        "Incompatible athlete",
                    )
                    self.lanes.append(lane(self.data["records"][k], c))
                check(len({l.physics for l in self.lanes}) == 1, "Unequal course or starts")
                self.period = 50 if c["body"] == "cat" else 8
                self.frame = self.observe(0)
            self.token = secrets.token_hex(16)
            self.paused, self.rate, self.target = True, 1, 0
            self.manual = []
            self.last = time.monotonic()
            return dict(token=self.token, course=self.c, frame=self.frame)
        except Exception:
            self.stop()
            raise

    def observe(self, ms):
        frames = [l.frame() for l in self.lanes]
        return dict(
            ms=max(f["ms"] for f in frames), lanes=frames, done=all(l.result for l in self.lanes)
        )

    def edit(self, spec):
        check(not self.rival and not self.frame["done"], "Race is closed")
        if self.c["sport"] == "running":
            j, v = spec["law"], spec["strength"]
            check(type(j) is int and j in (-1, 0, 1, 2, 3), "Invalid intervention")
            check(j <= 0 or engine.courses.EXTREME[j - 1] <= v <= 1, "Invalid strength")
            for lane in self.lanes:
                lane.override = None if j < 0 else (j, v)
        else:
            check(self.paused, "Pause before editing upcoming bars")
            c = self.c
            n = 1 if c["line"] in (24, 80) else 2
            bars = engine.ticket(c["body"], "hurdles", n, "ordinary", 0, spec["bars"])["bars"]
            active = [l for l in self.lanes if not l.result]
            safe = max(l.e.x for l in active) + 3.0
            for a, b in zip(c["bars"], bars):
                check(a == b or min(a[0], b[0]) > safe, "Keep bars within 3 m of the leader unchanged")
            changes = [lane.rebuild(bars) for lane in active]
            for apply in changes:
                apply()
            self.c = dict(c, bars=bars, tier="custom")
        self.manual.append(dict(at=self.frame["ms"], change=spec))

    def command(self, p):
        check(self.token and p["token"] == self.token, "Race replaced")
        op = p["op"]
        if op == "review":
            check(self.rival and self.frame["done"], "Wait for the finish")
            return self.pipe.ask(review=True)
        if op == "stop":
            self.stop()
            return {}
        if op == "play":
            self.last = time.monotonic()
            self.paused = False
        if op == "pause":
            self.paused = True
        if op == "rate":
            check(p["rate"] in (0.25, 0.5, 1) and not self.rival, "Invalid speed")
            self.rate = p["rate"]
        if op == "edit":
            self.edit(p["change"])
        if op == "call":
            check(self.rival and self.frame["open"] and not self.paused, "Call unavailable")
            self.frame = self.pipe.ask(ms=self.frame["ms"], call=True)
        if op == "tick" and not self.paused and not self.frame["done"]:
            now = time.monotonic()
            elapsed = now - self.last
            self.last = now
            if elapsed > 1:
                self.paused = True
            else:
                self.target += 1000 * elapsed * self.rate
                ms = int(self.target // self.period) * self.period
                if ms > self.frame["ms"]:
                    if self.rival:
                        self.frame = self.pipe.ask(ms=ms)
                    else:
                        for lane in self.lanes:
                            lane.advance(ms)
                        self.frame = self.observe(ms)
        return dict(frame=self.frame, paused=self.paused, manual=self.manual, course=self.c)
