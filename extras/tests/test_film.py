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


class FinishClip(unittest.TestCase):
    def test_distance_only_explains_an_actual_tiebreak(self):
        from types import SimpleNamespace as Box
        from extra_screen import distance_decision
        frames=[Box(lane=Box(name=n)) for n in ("North","West","East")]
        a,b,c=(7,7,1,76.58),(6,7,1,81.4),(7,7,1,76.24)
        self.assertIn("North edged East by 34 cm",distance_decision(frames,[a,b,c]))
        self.assertIn("East edged North by 34 cm",distance_decision(frames,[c,b,a]))
        for z in (a, (7,7,1,75.56), (7,7,0,76.57), (6,7,1,76.53)):
            self.assertEqual(distance_decision(frames,[a,b,z]),"")

    def test_distance_view_paints_from_real_poses_and_checks_span(self):
        import numpy as np
        from extra_screen import finish_lens
        from extra_meet import Ticket, Race, entrant
        # The lens uses tick zero of the supplied baseline. Move only the
        # in-memory camera test inputs to probe row order and visual bounds.
        lane=entrant("Base","Base","cat","Blitz")
        entries=[dict(lane,name=name) for name in ("Red","First","Last")]
        race=Race(Ticket(event="cat"),entries)
        try:
            frames=race.frames(0)
            for f in frames:
                f.passed=set(range(6))
            canvas=np.zeros((1080,1920,3),np.uint8)
            self.assertTrue(finish_lens(canvas,frames,0))
            self.assertTrue(canvas[158:381,1315:1904].any())
            self.assertFalse(canvas[381:].any())
            frames[0].x=6.
            self.assertFalse(finish_lens(canvas,frames,0))
        finally:
            race.close()
