"""Index-only checks. No physics, policy actions or connection to campaign services."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import performance as perf
from .catalog import digest, dump, read, snapshot


class Unit(unittest.TestCase):
    def test_match_deployment(self):
        rec = dict(checksum="abc", view="a", schema="legacy")
        key = perf.deployment("cat-running", rec)
        self.assertEqual(key, perf.deployment("cat-running", dict(rec, name="alias"), 400))
        self.assertNotEqual(key, perf.deployment("cat-running", rec, 256))
        self.assertNotEqual(key, perf.deployment("cat-hurdles", rec, 400))
        for field in ("checksum", "schema", "view", "recipe", "activation"):
            self.assertNotEqual(key, perf.deployment("cat-running", dict(rec, **{field: "changed"})))
        self.assertEqual(
            "Historical", perf.public_entry({"version": "Corrected"}, {"comparison": "B"})["version"]
        )

    def test_incomplete_invalid_and_conflicting_scores(self):
        index = perf.Index(dict(roster={}, records={}), {})
        index.available.add("abc")
        score = perf.cell(0, 10, None, -0.03)
        with self.assertRaises(ValueError):
            index.put("abc", "I", 24, {"hard": score}, {"hard": 10, "ordinary": 10})
        index.put("abc", "I", 24, {"hard": score}, {"hard": 10})
        with self.assertRaises(ValueError):
            index.put("abc", "I", 24, {"hard": perf.cell(1, 10, 3, 0.5)}, {"hard": 10})
        for args in [
            (0, 10, 1, 0),
            (1, 10, None, 0.3),
            (4, 3, 3, 0.4),
            (2, 3, 3, 2),
            (0, 0, None, 0),
            (2, 3, float("nan"), 0.2),
        ]:
            self.assertRaises(ValueError, perf.cell, *args)

    def test_catalog_and_score_binding(self):
        data = {"roster": {"k": {"archive": False}, "private": {"archive": True}}}
        with tempfile.TemporaryDirectory() as folder, patch.object(perf, "HOME", Path(folder)):
            self.assertIsNone(perf.load(data))
            raw = dump(
                dict(
                    schema=2,
                    catalog=digest(dump(data)),
                    links={"k": "A", "private": "B"},
                    tables={"A": {}, "B": {}},
                    asOf="now",
                )
            )
            p = Path(folder) / ("scores-" + digest(raw) + ".json")
            p.write_bytes(raw)
            (Path(folder) / "scores.current").write_text(digest(raw))
            self.assertEqual(list(perf.load(data)["tables"]), ["A"])
            self.assertIn("B", perf.load(data, True)["tables"])
            self.assertIsNone(perf.load(dict(data, changed=True)))
            p.write_bytes(raw + b" ")
            self.assertIsNone(perf.load(data))
            self.assertRaises(ValueError, perf.verified, p, digest(raw))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = snapshot()
        cls.index = perf.load(cls.data)
        if cls.index is None:
            raise RuntimeError("Prepare the score index with ./play --index first")

    def test_independent_grid_and_display(self):
        # Use the independent confirmation CSV and the already installed replay
        # tables as two cross-checks on the lookup actually served to the browser.
        with (perf.CORRECTION / "reports/III-confirmation.csv").open() as f:
            source = {(r["actor"], r["metres"], r["tier"]): r for r in csv.DictReader(f)}
        for n in (1, 2):
            for m in self.data["fields"][f"width{n}hard"]["members"]:
                uid = m["live"]
                sha = self.data["roster"][uid]["sha"]
                table = self.index["tables"][self.index["links"][uid]]
                for stage, code in (
                    ("dev", "hurdles-dev"),
                    ("validation", "hurdles-validation"),
                    ("I", "I"),
                    ("II", "II"),
                    ("III", "III"),
                ):
                    expected = self.data["evidence"][stage + str(n)].get(m["id"])
                    if expected is None:
                        continue
                    for tier in perf.TIERS:
                        actual = table[code][str(24 * n)][tier]
                        for field in ("won", "n", "speed", "progress"):
                            self.assertAlmostEqual(actual[field], expected[tier][field], places=10)
                        if stage == "III":
                            receipt = source[sha, str(24 * n), tier]
                            self.assertEqual(actual["won"], int(receipt["finishes"]))
                            self.assertEqual(
                                bool(actual.get("reference")), receipt["allowed"] == "False"
                            )
                            self.assertEqual(
                                actual["speed"], float(receipt["speed"]) if receipt["speed"] else None
                            )

    def test_fixed_evidence_all_four_events(self):
        path = perf.CORRECTION / "native/events/v2"
        roster = read(path / "roster.json")["fields"]
        proof = read(path / "independent-verified.json")
        matched = set()
        for rel, sha in proof["receipts"].items():
            _, _, event, length, filename = rel.split("/")
            r = roster[event]["records"][filename[:-5]]
            table = self.index["tables"].get(perf.deployment(event, r), {}).get("fixed-independent")
            if not table:
                continue
            dist = perf.LINES[event] * (2 if length == "extended" else 1)
            packet = json.loads(perf.verified(path.parent / rel, sha))
            self.assertEqual(packet["actor"], r["checksum"])
            for tier in perf.TIERS:
                actual = table[str(dist)][tier]
                group = [q for q in packet["rows"] if q["tier"] == tier]
                speeds = [dist / q["time"] for q in group if q["finish"]]
                self.assertEqual((actual["won"], actual["n"]), (len(speeds), len(group)))
                self.assertAlmostEqual(actual["speed"], sum(speeds) / len(speeds) if speeds else None)
            matched.add((event, length))
        self.assertEqual(matched, {(e, n) for e in perf.LINES for n in ("primary", "extended")})

    def test_verified_supplement_coverage(self):
        spec = read(perf.PRESENT / "supplement/registration.json")
        races = 0
        for a in spec["roster"]["entries"]:
            t = self.index["tables"][perf.deployment(a["event"], a["record"], a["clock"])]["supplement"]
            self.assertEqual(len(t), 2)
            for cells in t.values():
                self.assertEqual(perf.counts(cells), dict(ordinary=128, nominal=32, hard=64))
                races += sum(perf.counts(cells).values())
        self.assertEqual(races, 36288)
