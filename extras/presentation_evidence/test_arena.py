"""Test both sides of the switch on disposable playlists, never on user races."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from . import arena, dispatch
from .safety import atomic, sha
from .test_isolation import load


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root,self.pop=arena.folders(self.work)
        self.root.mkdir(parents=True)
        self.pop.mkdir()
        self.file=self.pop/"enabled"
        self.file.write_text(f"{arena.END}\n")
        self.original=arena.stamp(self.file)
        self.now=arena.RETURN_BY-1800
        with closing(sqlite3.connect(self.pop/"board.sqlite")) as db:
            db.executescript("""CREATE TABLE jobs(id TEXT, status TEXT, tries INTEGER);
            CREATE TABLE refs(job TEXT, name TEXT);
            INSERT INTO jobs VALUES ('a','ready',1),('b','pending',0),('c','busy',1);
            INSERT INTO refs VALUES ('b','custom-new'),('c','automatic');""")
        self.art=self.pop/"Population Arena.html"
        self.art.write_text("unchanged")
        self.before=[sha(p) for p in (self.art,self.pop/"board.sqlite")]

    def check_preservation(self):
        self.assertEqual(self.before,[sha(p) for p in (self.art,self.pop/"board.sqlite")])

    def test_live_source_paths_against_disposable_board(self):
        src=Path(__file__).resolve().parents[3]/"rl-population/extras/population"
        if not (src/"server.py").exists():
            self.skipTest("Private Arena checkout required")
        env=dict(time=SimpleNamespace(time=lambda:self.now),sqlite3=sqlite3,LOCAL=self.pop,
                 s=SimpleNamespace(LOCAL=self.pop,safe=lambda:True))
        for name,fns in (("backfill","target"),("server","custom"),("after","permitted permitted_time")):
            load(src,env,name,fns)
        self.assertEqual(env["target"](),2)
        self.assertTrue(dispatch.visual_open(self.work,self.now))
        arena.hold(self.work,self.now,True)
        self.assertFalse(dispatch.visual_open(self.work,self.now))
        self.assertEqual(env["target"](),0)
        self.assertFalse(env["permitted"]())
        self.assertFalse(env["permitted_time"]())
        with self.assertRaisesRegex(ValueError,"No scoring capacity"):
            env["custom"]({})
        self.check_preservation()
        # The old consumer may finish an in-flight race. No reset of pending work.
        with closing(sqlite3.connect(self.pop/"board.sqlite")) as db:
            db.execute("UPDATE jobs SET status='ready' WHERE id='c'")
            db.execute("INSERT INTO jobs VALUES('d','pending',0)")
            db.execute("INSERT INTO refs VALUES('d','automatic')")
            db.commit()
        self.assertEqual(env["target"](),0)
        self.assertTrue(arena.tick(self.work,arena.RETURN_BY))
        self.assertEqual(env["target"](),2)
        self.assertEqual(arena.stamp(self.file),self.original)
        self.assertEqual(arena.count(self.pop),dict(ready=2,pending=2))

    def test_watchdog_restore_completion_deadline_and_rollback(self):
        with self.assertRaises(ValueError):
            arena.hold(self.work,self.now,False)
        arena.hold(self.work,self.now,True)
        self.assertTrue(arena.held(self.work))
        self.assertFalse(arena.tick(self.work,self.now))
        for reason in ("completion","reserve","rollback"):
            for p in self.root.glob("*"):
                if p.name!="arena-hold.json":
                    p.unlink()
            if reason=="completion":
                status=dict(at=self.now,mode="presentation",reason="Panel complete",active=1)
                atomic(self.root/"status.json",status)
                self.assertFalse(arena.tick(self.work,self.now))
                atomic(self.root/"status.json",dict(status,active=0))
            elif reason=="reserve":
                atomic(self.root.parent/"status.json",dict(scoring_stop=self.now))
            else:
                (self.root.parent/"status.json").unlink()
                atomic(self.root/"approved.json",{})
                atomic(self.root/"protected-only",{})
            self.assertTrue(arena.tick(self.work,self.now))
            self.assertFalse(arena.tick(self.work,self.now))
            self.assertEqual(arena.stamp(self.file),self.original)
            self.check_preservation()
            (self.root/"arena-restored.json").unlink()
            arena.hold(self.work,self.now,True)

    def test_crash_after_link_and_conflicting_operator_edit(self):
        with patch.object(Path,"unlink",side_effect=OSError("interrupted")),self.assertRaises(OSError):
            arena.hold(self.work,self.now,True)
        self.assertTrue(arena.tick(self.work,self.now))
        self.assertEqual(arena.stamp(self.file),self.original)
        (self.root/"arena-restored.json").unlink()
        arena.hold(self.work,self.now,True)
        self.file.write_text("operator\n")
        with self.assertRaises(ValueError):
            arena.tick(self.work,arena.RETURN_BY)
        self.assertEqual(self.file.read_text(),"operator\n")
        self.assertEqual(arena.stamp(self.pop/arena.HELD),self.original)
        self.check_preservation()

    def test_missing_marker_is_not_an_authorization(self):
        self.file.unlink()
        self.assertTrue(dispatch.visual_open(self.work,self.now))
        with self.assertRaises(ValueError):
            arena.hold(self.work,arena.RETURN_BY,True)
