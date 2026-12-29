"""Local integration tests on disposable exhibition starts and verified recordings."""

import tempfile
import threading
import unittest
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import app
from . import catalog as db
from . import engine as e
from . import sessions as sessions


def setUpModule():
    global data
    db.verify_sources()
    data = db.snapshot()


def policy(name, event, version=None):
    choices = [
        a
        for a in data["roster"].values()
        if a["name"] == name and a["event"] == event and (not version or a["version"] == version)
    ]
    return max(choices, key=lambda a: (a["version"] == "Corrected", len(a["shows"])))["id"]


def record(k):
    return data["records"][k]


def run_ref(r, c):
    args = (r, e.controller(r), c["key"])
    if c["sport"] == "running":
        return e.sim.run(*args, e.zones(c), c["line"], c["cap"], True)
    return e.sim.jump(
        *args,
        tuple((float(x), int(h)) for x, h in c["bars"]),
        c["cap"],
        True,
        line=c["line"],
        native_sensors=True,
    )


def assert_parity(test, lane, ref):
    dt = ref["dt"]
    test.assertEqual(lane.physics, ref["physics"])
    test.assertEqual(lane.tick, round(ref["elapsed"] / dt))
    for k in lane.result:
        test.assertEqual(lane.result[k], ref[k], k)
    if isinstance(lane, e.Jumper):
        np.testing.assert_array_equal(lane.e.trace[: lane.tick + 1], ref["qpos"])
    else:
        np.testing.assert_array_equal(lane.distances, ref["trajectory_x"])
        ix = np.minimum(np.arange(len(lane.trace)) * lane.e.skip, lane.tick)
        np.testing.assert_array_equal(lane.trace, np.asarray(ref["qpos"])[ix])
    test.assertEqual(ref["commands"], len(lane.trace) - 1)


class Parity(unittest.TestCase):
    def compare(self, k, c):
        r = record(k)
        ref = run_ref(r, c)
        with closing((e.Runner if c["sport"] == "running" else e.Jumper)(r, c)) as lane:
            for t in (240, 600, 3200, 12000, 12040, 80000):
                lane.advance(t)
            assert_parity(self, lane, ref)
        return ref

    def test_both_lengths(self):
        for name, body, sport in [
            ("Leap", "biped", "running"),
            ("Switch", "biped", "running"),
            ("Blitz", "cat", "running"),
            ("Mix2", "biped", "hurdles"),
            ("Fast Living", "biped", "hurdles"),
            ("Vault", "cat", "hurdles"),
            ("cat-sd1 75204-copy", "cat", "hurdles"),
        ]:
            for n in (1, 2):
                with self.subTest(name=name, n=n):
                    self.compare(policy(name, body + "-" + sport), e.ticket(body, sport, n, "hard", 0))

    def test_recovery_clock_and_rendering(self):
        for k in ["width2ordinary", "width2hard"]:
            row = next(
                r
                for r in data["fields"][k]["members"]
                if r["finish"] and r["elapsed"] > 12 and r["width"] == 256
            )
            ref = self.compare(row["live"], row["course"])
            self.assertGreater(ref["commands"], 1500)
            self.assertEqual(row["time"], ref["time"])
            q = np.array(ref["qpos"])
            from geometry import axes

            p, radii, _, _ = axes("walk", q[[0, 6001]])
            with closing(e.Jumper(record(row["live"]), row["course"])) as lane:
                np.testing.assert_allclose(
                    lane.skeleton.pose(q[6001]), p[1].reshape(-1, 4), atol=0.000006
                )
                np.testing.assert_allclose(lane.skeleton.radius, radii)

    def test_spacing(self):
        for spot in ("11.75", "13.0", "13.5", "13.75"):
            for row in data["fields"]["gap" + spot]["members"]:
                c = row["course"]
                r = record(row["live"])
                with closing(e.Jumper(r, c)) as lane:
                    lane.advance(12000)
                    self.assertEqual(lane.ms, round(row["elapsed"] * 1000))
                    for key in ("finish", "time", "failure", "prefix", "metres"):
                        self.assertEqual(lane.result[key], row[key])
                    self.assertEqual(lane.physics, row["physics"])

    def test_historical_clocks(self):
        for n in (256, 400, 1600):
            k = next(k for k, a in data["roster"].items() if a["clock"] == n)
            r = record(k)
            with patch.object(e.sim, "load", return_value=lambda x: x):
                act = e.controller(r)
                sample = np.ones(21 if r["body"] == "cat" else 18, dtype=np.float32)
                for step in range(n + 8):
                    out = act(sample)
                    self.assertAlmostEqual(out[-1], max(0, 1 - step / n))
                    np.testing.assert_array_equal(out[:-1], sample[:-1])
                self.assertEqual(sample[-1], 1)
                self.assertEqual(e.controller(r)(sample)[-1], 1)
            self.compare(
                k, e.ticket(r["body"], data["roster"][k]["event"].split("-")[1], 1, "ordinary", 1)
            )

    def test_angular_and_contact_boundaries(self):
        for k in ("cat-hurdles-1-ordinary", "cat-hurdles-2-hard"):
            for m in data["fields"][k]["members"]:
                if not m["finish"]:
                    ref = self.compare(m["live"], m["course"])
                    self.assertEqual(ref["stop_tick"], round(ref["elapsed"] / 0.01))
                    break

    def test_future_gate_rebuild(self):
        for name, body in [("Fast Living", "biped"), ("Vault", "cat")]:
            r = record(policy(name, body + "-hurdles"))
            c = e.ticket(body, "hurdles", 1, "ordinary", 0)
            with closing(e.Jumper(r, c)) as lane:
                lane.advance(400)
                z = lane.e.data.qpos.copy()
                lane.rebuild(c["bars"])()
                np.testing.assert_array_equal(z, lane.e.data.qpos)
                lane.advance(40000)
                assert_parity(self, lane, run_ref(r, c))
            with closing(e.Jumper(r, c)) as lane:
                lane.advance(200)
                bars = [list(b) for b in c["bars"]]
                bars[-1][1] = 30
                bars[-1][0] -= 0.2
                old = lane.e.model
                lane.rebuild(bars)()
                self.assertIsNot(lane.e.model, old)
                g = lane.e.model.geom("gate" + str(len(bars) - 1))
                self.assertAlmostEqual(g.pos[0] - getattr(lane.e, "x0", 0), bars[-1][0])
                self.assertAlmostEqual(g.size[2], 0.15)
                self.assertEqual(lane.e.bars[-1][1], 0.30)
                lane.advance(40000)
                self.assertTrue(lane.result)

    def test_intervention(self):
        c = e.ticket("biped", "running", 1, "nominal", 4)
        r = record(policy("Switch", "biped-running"))

        def motion(mode):
            with closing(e.Runner(r, c)) as l:
                l.advance(400)
                l.override = mode
                l.advance(1200)
                l.override = None
                l.advance(2000)
                self.assertEqual(l.law, 0)
                return l.trace

        a = motion((1, 0.4))
        np.testing.assert_array_equal(a, motion((1, 0.4)))
        self.assertFalse(np.array_equal(a, motion(None)))


class Contracts(unittest.TestCase):
    def test_compatible(self):
        for k, a in data["roster"].items():
            if a["archive"]:
                continue
            with self.subTest(name=a["name"], identity=k):
                sport = a["event"].split("-")[1]
                cls = e.Jumper if sport == "hurdles" else e.Runner
                with closing(cls(record(k), e.ticket(a["body"], sport, 1, "ordinary", 0))) as lane:
                    lane.step()
                    self.assertTrue(np.isfinite(lane.e.data.ctrl).all())

    def test_bad_entrants(self):
        spec = dict(mode="live", body="biped", sport="running", length=1, tier="hard", index=33)
        s = sessions.Session(data)
        k = policy("Leap", "biped-running")
        for ids in [[], [k] * 4, [policy("Vault", "cat-hurdles")], ["../../"]]:
            with self.assertRaises((ValueError, KeyError)):
                s.start(dict(spec, ids=ids))
        live = s.start(dict(spec, ids=[k]))
        s.stop()
        with self.assertRaises(ValueError):
            s.command(dict(op="play", token=live["token"]))
        with self.assertRaises(ValueError):
            e.ticket("biped", "running", 1, "ordinary", 10000)
        with self.assertRaises(ValueError):
            e.ticket("biped", "hurdles", 1, "ordinary", 0, [[2, 32], [13, 22], [20, 12]])

    def test_native_clock_crossover(self):
        clocks = {
            a["clock"]
            for a in data["roster"].values()
            if a["event"] == "cat-hurdles" and a["name"] == "Blitz"
        }
        self.assertEqual(clocks, {400})

    def test_three_lanes_and_disconnect(self):
        ids = [policy(name, "biped-running") for name in ("Leap", "Switch", "Flux")]
        spec = dict(
            mode="live", body="biped", sport="running", length=1, tier="nominal", index=17, ids=ids
        )
        s = sessions.Session(data)
        with patch.object(sessions.time, "monotonic", return_value=10.0) as now:
            token = s.start(spec)["token"]
            self.addCleanup(s.stop)
            s.command(dict(op="play", token=token))
            now.return_value += 0.5
            f = s.command(dict(op="tick", token=token))
            self.assertEqual([lane["ms"] for lane in f["frame"]["lanes"]], [496] * 3)
            now.return_value += 10
            paused = s.command(dict(op="tick", token=token))
            self.assertTrue(paused["paused"])
            self.assertEqual(paused["frame"]["ms"], 496)

    def test_isolated_server(self):
        with patch.object(app, "snapshot", return_value=data), app.server(0) as http:
            t = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
            t.start()
            try:
                origin = "http://" + http.authority
                for path, headers, expected in [
                    ("/api/submit", {}, 404),
                    ("/race/start", {"Origin": "http://another-host"}, 400),
                    ("/api/pack", {"Host": "another-host"}, 400),
                ]:
                    with closing(HTTPConnection(http.authority, timeout=5)) as conn:
                        conn.request(
                            "POST",
                            path,
                            b"{}",
                            {"Content-Type": "application/json", "Origin": origin, **headers},
                        )
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, expected)
                self.assertIsNone(http.session.token)
            finally:
                http.shutdown()
                t.join()

    def test_rival(self):
        pipe = sessions.Pipe()
        self.addCleanup(pipe.close)
        for run in ["leg", "all"]:
            fs = []
            for seed in [7101, 7105]:
                f = pipe.ask(runner=run, seed=seed, key=374014)
                self.assertTrue(f["open"])
                self.assertEqual(len(f["lanes"]), 1)
                fs.append(pipe.ask(ms=3800))
                self.assertEqual(len(fs[-1]["lanes"]), 1)
                with self.assertRaises(ValueError):
                    pipe.ask(review=True)
                g = pipe.ask(ms=3800, call=True)
                self.assertEqual(g["target"], 3800)
                self.assertEqual(len(g["lanes"]), 2)
                with self.assertRaises(ValueError):
                    pipe.ask(ms=3800, call=True)
                final = pipe.ask(ms=20000)
                self.assertIn(final["winner"], ["ppo", "audience", "tie"])
                self.assertTrue(pipe.ask(verify=True)["verified"])
                if seed == 7101:
                    tape = pipe.ask(review=True)["history"]
                    self.assertEqual(tape[-1], final)
                    self.assertEqual(len(tape[0]["lanes"]), 2)
                    self.assertEqual(tape[0]["lanes"][0]["pose"], tape[0]["lanes"][1]["pose"])
            self.assertEqual(*fs)

    def test_read_only_archive(self):
        with self.assertRaises(ValueError):
            db.bundle(data, ["k"] * 65)
        with self.assertRaises(KeyError):
            db.bundle(data, ["unregistered"])
        k = next(iter(data["packets"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(db, "BULK", Path(tmp)):
            (Path(tmp) / (data["packets"][k] + ".gz")).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                db.bundle(data, [k])
        for f in data["fields"].values():
            self.assertFalse(f.get("custom"))
            self.assertTrue(all(m["status"] == "ready" for m in f["members"]))
            self.assertFalse(any(data["roster"][m["live"]]["archive"] for m in f["members"]))
        for k in ("width1ordinary", "width2hard"):
            self.assertEqual({a["width"] for a in data["fields"][k]["members"]}, {0, 64, 128, 256})

    def test_reserves(self):
        with patch.object(Path, "is_mount", return_value=False):
            self.assertRaises(ValueError, db.space)
