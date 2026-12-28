"""Disposable registration and interruption tests. No policy loading or simulation."""
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from . import panel, roster, scoring, summary
from .safety import Hold, atomic, data, digest, sha

_NATIVE_JUDGE = scoring._judge


def _roster(workspace):
    entries = []

    def add(uid, event, priority=2, **kw):
        source = workspace / "fake-actors" / uid
        atomic(source, f"synthetic {len(entries) % 77}".encode())
        h = sha(source)
        native = 256 if uid.startswith(("cat-exhibition-", "cat-study-")) else roster.CLOCK[event]
        row = dict(id=uid, event=event, clock=native, evaluation=roster.VERSION, priority=priority,
                   sha256=h, interface_verified=True, **kw,
                   record=dict(body=event.split("-")[0], checksum=h, path=str(source.relative_to(workspace))))
        row["row_sha256"] = digest(row)
        entries.append(row)

    for event, n, control in (("cat-running", 3, "cat-exhibition-blitz"),
                              ("cat-hurdles", 3, "cat-hurdles-vault"),
                              ("biped-hurdles", 4, "biped-hurdles-spring"),
                              ("biped-running", 10, "biped-tempo")):
        for i in range(n):
            add(control if not i else control + str(i), event, priority=1)
    for arm in roster.CATS:
        add("cat-pilot-" + arm.lower(), "cat-running")
        for seed in range(40011, 40124, 16):
            add(f"cat-study-{seed}-{arm}", "cat-running", comparison="original-12.8", arm=arm, seed=seed)
        for seed in roster.CAT_SEEDS:
            add(f"endurance-{seed}-{arm}", "cat-running", comparison="endurance", arm=arm, seed=seed,
                tier1_arm="T1" if arm == "Blitz" else None)
    for event, seeds in (("cat-running", roster.CAT_SEEDS), ("biped-running", roster.BIPED_SEEDS)):
        for seed in seeds:
            for arm in (("T5", "T6") if event == "cat-running" else ("T1", "T5", "T6")):
                add(f"{event}-{seed}-{arm}", event, tier1_arm=arm, seed=seed)
    for seed in (207731, 207732, 207733):
        for arm in ("familiar", "randomized"):
            add(f"geometry-{seed}-{arm}", "biped-hurdles", comparison="geometry", arm=arm, seed=seed)
    for p in ("walker1", "walker3"):
        for tag in ("selected", "final"):
            add(f"biped-{p}-{tag}", "biped-running")
    return dict(entries=entries)


def _synthetic(batch, entry, length):
    line = length * batch.spec["cards"][entry["event"]]["line"]

    def judge(case):
        k = case["key"]
        return dict(key=k, distance=line, start=f"pose-{k}", physics="synthetic", sections=[],
                    metres=line, time=line/5, elapsed=line/5, dt=.01, finish=True, failure=None)
    return judge


@contextmanager
def disposable(workspace, auth=("build", "permit")):
    """Private fixture with real v1 registration, v2 cursor and v1 summaries."""
    if not workspace.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()) or (
            workspace / "rl-presentation-local/supplement").exists():
        raise ValueError("Use a fresh disposable workspace")
    cards = {k: dict(line=line, cap=cap, easy=True) for k, (line, cap) in panel.DISTANCES.items()}
    protocol = workspace / panel.LOCAL / panel.VERSION / "protocol.json"
    if not protocol.exists():
        atomic(protocol, {"semantics": "synthetic"})
    with ExitStack() as stack:
        stack.enter_context(patch.object(panel, "benchmark", return_value=(cards, {})))
        spec = panel.design(workspace, _roster(workspace))
        seal = panel.stage(workspace, spec)
        stack.enter_context(patch.object(scoring, "REGISTRATION", seal))
        stack.enter_context(patch.object(scoring, "_judge", _synthetic))
        for module in (panel, summary):
            stack.enter_context(patch.object(module, "science", return_value=auth))
        yield seal


class FakeLease:
    def __init__(self, registration):
        self.registration = registration
        self.scope = "fixture"
        self.token = None
        self.released = set()
        self.valid = True

    def validate(self):
        if not self.valid:
            raise Hold("revoked")

    def allow(self, batch):
        self.validate()

    def bind(self, token, batch):
        self.validate()
        self.token = token

    def verify_released(self, token):
        if token not in self.released:
            raise Hold("active owner")


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seal = self.enterContext(disposable(self.work))
        self.root = self.work / "rl-presentation-local/supplement"
        self.lease = FakeLease(self.seal)
        self.db = self.enterContext(closing(sqlite3.connect(self.root / "work.sqlite")))

    def test_manifest(self):
        plan = scoring.verify(self.work)
        self.assertEqual((plan["registration"], plan["batches"], plan["races"]), (self.seal, 2268, 36288))
        self.assertEqual(plan["order"], list(scoring.ORDER))
        with self.db:
            self.db.execute("DELETE FROM batches WHERE rowid=1")
        with self.assertRaisesRegex(Hold, "missing batch"):
            scoring.verify(self.work)

    def test_cursor_and_aggregate(self):
        for i in range(3*28):
            self.assertTrue(scoring.run_one(self.work, self.lease))
            if i == 82:
                self.assertEqual(summary.collect(self.work, self.seal), [])
        cards = summary.collect(self.work, self.seal)
        self.assertEqual(len(cards), 1)
        self.assertIn(panel.LABEL + " · " + scoring.ORDER[0], cards[0]["title"])
        self.assertEqual(len(cards[0]["rows"]), 3*2*4)
        self.assertEqual(self.db.execute("SELECT count(*) FROM progress_v2").fetchone(), (0,))
        self.assertTrue(scoring.run_one(self.work, self.lease))
        uid, = self.db.execute("SELECT athlete FROM batches WHERE token=?", (self.lease.token,)).fetchone()
        self.assertTrue(uid.startswith("cat-hurdles"))

    def test_order_and_unique_claims_without_generic(self):
        schedule = scoring.ranks(data(self.root / "registration.json"))
        batch = scoring.ResidualBatch(self.work, self.lease)
        for rank, name in enumerate(scoring.ORDER):
            a, b = batch.claim(), batch.claim()
            self.assertEqual(schedule[a["athlete"]], rank, name)
            self.assertNotEqual(a["id"], b["id"])
            # Occupy the remaining slots of this cohort to check the cursor.
            with self.db:
                self.db.executemany("UPDATE batches SET status='running',token=id WHERE athlete=? "
                                    "AND status='deferred'",
                                    [(uid,) for uid, r in schedule.items() if r == rank])
            self.assertIsNone(batch.claim(), "Later cohort bypassed incomplete work")
            with self.db:
                self.db.execute("UPDATE batches SET status='done' WHERE status='running'")
        self.assertFalse(scoring.run_one(self.work, self.lease))

    def test_yield_resume_exact_prefix_no_double_scoring(self):
        scored = []

        def interrupt(batch, entry, length):
            run = _synthetic(batch, entry, length)

            def race(case):
                if len(scored) == 5:
                    self.lease.valid = False
                    self.lease.validate()
                scored.append(case["key"])
                return run(case)
            return race
        with patch.object(scoring, "_judge", interrupt), self.assertRaisesRegex(Hold, "revoked"):
            scoring.run_one(self.work, self.lease)
        token = self.lease.token
        with self.assertRaisesRegex(Hold, "revoked"):
            scoring.recover(self.work, self.lease, token)
        lease = FakeLease(self.seal)
        with self.assertRaisesRegex(Hold, "active owner"):
            scoring.recover(self.work, lease, token)
        lease.released.add(token)
        self.assertTrue(scoring.recover(self.work, lease, token))
        self.assertFalse(scoring.recover(self.work, lease, token))
        with patch.object(panel, "science", side_effect=Hold("stale grant")), self.assertRaises(Hold):
            scoring.run_one(self.work, lease)
        self.assertIsNone(lease.token)
        self.assertEqual(self.db.execute("SELECT count(*) FROM batches WHERE status='retry'").fetchone(), (1,))

        def resume(batch, entry, length):
            run = _synthetic(batch, entry, length)

            def race(case):
                scored.append(case["key"])
                return run(case)
            return race
        with patch.object(scoring, "_judge", resume):
            self.assertTrue(scoring.run_one(self.work, lease))
        self.assertNotEqual(lease.token, token)
        self.assertEqual(scored, [row["key"] for row in panel.cases()[:16]])
        packet, = self.db.execute("SELECT packet FROM batches WHERE status='done'").fetchone()
        entry = data(self.root/"receipts"/(packet+".json"))
        self.assertEqual([row["key"] for row in entry["rows"]], scored)
        self.assertEqual(entry["owner"]["token"], lease.token)

    def test_partial_corruption_and_authorization_change(self):
        batch = scoring.ResidualBatch(self.work, self.lease)
        job = batch.claim()
        batch.progress(job, panel.cases()[0])
        with self.assertRaisesRegex(Hold, "Out-of-order"):
            batch.progress(job, panel.cases()[0])
        self.lease.released.add(job["token"])
        scoring.recover(self.work, self.lease, job["token"])
        with patch.object(panel, "science", return_value=("b", "new")):
            with self.assertRaisesRegex(Hold, "authorization"):
                scoring.run_one(self.work, self.lease)
        with self.assertRaisesRegex(Hold, "Released or foreign"):
            batch.progress(job)
        with self.db:
            self.db.execute("UPDATE progress_v2 SET sha='wrong'")
        self.lease.released.add(self.lease.token)
        scoring.recover(self.work, self.lease, self.lease.token)
        with self.assertRaisesRegex(Hold, "Changed partial"):
            scoring.run_one(self.work, self.lease)

    def test_recover_from_interruption_before_final_commit(self):
        with patch.object(panel.Batch, "finish", side_effect=OSError("injected")), self.assertRaises(OSError):
            scoring.run_one(self.work, self.lease)
        self.lease.released.add(self.lease.token)
        scoring.recover(self.work, self.lease, self.lease.token)
        with patch.object(scoring, "_judge", side_effect=AssertionError("duplicate simulation")):
            scoring.run_one(self.work, self.lease)
        self.assertEqual(self.db.execute("SELECT count(*) FROM batches WHERE status='done'").fetchone(), (1,))

    def test_registration_and_actor_change(self):
        self.lease.registration = "other"
        with self.assertRaisesRegex(Hold, "Wrong registration"):
            scoring.run_one(self.work, self.lease)
        self.lease.registration = self.seal
        atomic(self.work / "fake-actors" / "cat-exhibition-blitz", b"wrong")
        with self.assertRaisesRegex(Hold, "Wrong checkpoint"):
            scoring.run_one(self.work, self.lease)
        self.assertFalse((self.root / "receipts").exists())

    def test_scientific_parity_with_v1_on_synthetic_engine(self):
        # Drive both paths with a tiny stateless substitute for MuJoCo. It
        # records exactly what changed between the simulators' call sites.
        base = self.work / "fake-scientific-build"
        batch = scoring.ResidualBatch(self.work, self.lease)
        active = dict(path=str(base), semantics=batch.spec["semantics"])
        atomic(self.work / panel.LOCAL / "r41/active.json", active)

        def module(**kwargs):
            return SimpleNamespace(__file__=str(base / "fake/module.py"), **kwargs)

        def trace(rec, act, key, layout, line, cap, sensors):
            # A policy's clock starts afresh at each scenario.
            ticks = [act([0.]*21)[20] for _ in range(2)]
            return dict(key=key, distance=line, cap=cap, course=layout, sensors=sensors,
                        actor=rec["checksum"], clock=ticks)

        sim = module(load=lambda r: (lambda obs: obs),
                     run=lambda *args: trace(*args, False),
                     jump=lambda r, a, k, x, c, line, native_sensors: trace(r, a, k, x, line, c, native_sensors))
        lengths = module(running=lambda *x: x, hurdles=lambda *x: x)
        modules = dict(fixed_race=SimpleNamespace(sim=sim, lengths=lengths),
                       correction=SimpleNamespace(provenance=module(semantics=lambda: active["semantics"])))
        entries = batch.spec["roster"]["entries"]
        with patch.dict("sys.modules", modules):
            for event in panel.DISTANCES:
                entry = next(e for e in entries if e["event"] == event)
                for length in (1, 2):
                    for offset in (0, 32, 160):
                        job = dict(athlete=entry["id"], length=length, offset=offset)
                        with patch.object(batch, "claim", return_value=job), patch.object(batch, "finish") as end:
                            panel.evaluate_batch(batch)
                        predict = _NATIVE_JUDGE(batch, entry, length)
                        observed = [dict(predict(c), tier=c["tier"])
                                    for c in panel.cases()[offset:offset + panel.BATCH]]
                        end.assert_called_once_with(job, observed)
                        if event == "cat-running":
                            self.assertTrue(all(r["clock"] == [1., 255/256] for r in observed))
