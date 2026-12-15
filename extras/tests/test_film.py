"""Recordings and screening copies enter the same verified re-simulation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from extra_play import load_replay


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReplayFiles(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.movie = Path(directory.name)/"race-pool.mp4"
        self.meta = self.movie.with_suffix(".json")
        self.copies = self.movie.with_name("copies.json")
        self.race = {"ticket": {"event": "pool"}, "version": "extra-1"}
        self.data = dict(name="race-pool", data=self.race, frames=1525, sha256=digest(b"master"))
        self.movie.write_bytes(b"master")
        self.meta.write_text(json.dumps(self.data))

    def test_live_and_filmed(self):
        self.assertEqual(load_replay(self.movie), self.race)
        self.assertEqual(load_replay(self.meta), self.race)
        self.meta.write_text(json.dumps(self.race))
        self.assertEqual(load_replay(self.meta), self.race)
        with self.assertRaises(ValueError):
            load_replay(self.movie)

    def test_compact_copy_binds_to_matching_full_record(self):
        self.movie.write_bytes(b"small")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_replay(self.movie)
        row = dict(master_sha256=digest(b"master"), copy_sha256=digest(b"small"), frames=1525)
        self.copies.write_text(json.dumps({"race-pool": row}))
        self.assertEqual(load_replay(self.movie), self.race)
        for key in row:
            self.copies.write_text(json.dumps({"race-pool": {**row, key: 0}}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_replay(self.movie)

    def test_other_event_or_teaching_clip(self):
        self.meta.write_text(json.dumps({**self.data, "name": "race-walk"}))
        with self.assertRaisesRegex(ValueError, "single full event"):
            load_replay(self.movie)
        self.meta.write_text(json.dumps(dict(name="height", data={"heights": [12,26,40]})))
        with self.assertRaisesRegex(ValueError, "single full event"):
            load_replay(self.meta)
        self.meta.unlink()
        with self.assertRaisesRegex(ValueError, "beside"):
            load_replay(self.movie)
