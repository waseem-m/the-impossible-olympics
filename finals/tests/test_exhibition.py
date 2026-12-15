"""Replay integrity and roster checks on an unscored development exhibition."""
import json
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lineup import check_roster
from meet import Heat, create, recorded, check_replay, LIVE_LENGTHS


class Exports(unittest.TestCase):
    def test_complete_or_source_only(self):
        with TemporaryDirectory() as folder:
            roster=Path(folder)/"roster"
            self.assertFalse(check_roster(roster))
            roster.mkdir()
            with self.assertRaises(OSError):
                check_roster(roster)
            for group,keys in (("cats",["Blitz","Atlas","Jolt"]),("walker",[f"walker-{i}.pt" for i in range(3)])):
                ids={}
                for k in keys:
                    file=roster/(k+".pt" if group=="cats" else k)
                    file.write_text(k)
                    ids[k]=hashlib.sha256(file.read_bytes()).hexdigest()
                (roster/(group+".json")).write_text(json.dumps({"hashes":ids}))
            self.assertTrue(check_roster(roster))
            (roster/"Jolt.pt").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"Jolt"):
                check_roster(roster)


class Replays(unittest.TestCase):
    def test_hand_off_across_frames(self):
        # A call at 2.31 s may first affect the decision at 2.35 s.
        source=Heat(create("Relay",81008,seconds=20))
        self.addCleanup(source.close)
        source.run_to(2.31)
        self.assertTrue(source.issue("physics",2,5))
        self.assertTrue(source.issue("swap",1,2))
        source.run_to(2.36)
        self.assertEqual(source.history[46],[0,100,0,1,2])
        self.assertEqual(source.history[47],[2,5,0,2,1])
        self.assertTrue(source.issue("release"))
        source.run_to(20.)
        result=json.loads(json.dumps(source.result()))
        self.assertEqual(result["inputs"][-1],[48,"release"])
        self.assertEqual(result["state_action_sha256"][0],result["state_action_sha256"][3])
        self.assertNotEqual(result["state_action_sha256"][1],result["state_action_sha256"][4])
        replay=recorded(result)
        self.addCleanup(replay.close)
        self.assertFalse(replay.issue("swap",0,2))
        replay.run_to(20.)
        check_replay(result,replay.result())
        changed=dict(result,metres=[0.,0.,0.])
        with self.assertRaisesRegex(ValueError,"metres"):
            check_replay(changed,replay.result())
        with self.assertRaises(ValueError):
            recorded(dict(result,files={}))
        with self.assertRaises(ValueError):
            recorded(dict(result,inputs=[]))
        result['tape'][48][3]=0
        with self.assertRaisesRegex(ValueError,"48"):
            recorded(result)

    def test_cup_timing(self):
        for sec in LIVE_LENGTHS:
            clock=create("Medley",seconds=sec)
            self.assertEqual(clock.decisions,20*sec)
            self.assertEqual(tuple(x[0] for x in clock.changes),(0,5*sec,10*sec,15*sec))
            self.assertEqual(tuple(x[1:] for x in clock.changes),((0,100),(1,25),(2,5),(0,100)))
            self.assertEqual(create("Medley",81007,seconds=sec),clock)
            self.assertEqual(len(create("Hurdles",81007,seconds=sec).obstacles),7*sec//20)

