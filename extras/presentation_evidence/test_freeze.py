"""Presentation cutover checks in disposable workspaces. No services or scoring."""
from contextlib import closing
from datetime import timedelta
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import display, freeze, panel, summary
from .safety import Hold, atomic, data, sha


class TestFreeze(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work=Path(temp.name).resolve()
        self.root=self.work/"rl-presentation-local"
        self.cut=freeze.PRESENTATION
        self.tick=self.cut-timedelta(minutes=15)
        self.page,self.proof,self.journal=freeze._paths(self.root,self.cut)

    def test_real_work_and_completion_status(self):
        spec=dict(roster={"entries":[dict(id="A",priority=1)]},panel=panel.cases(),
                  protocol="fixed-distance-v2",revision="presentation-v1",
                  comparisons=[dict(pairs=[["A","A"]],name="demo",role="deployment")],
                  budget=dict(deployments=1,races=448,batches=28))
        base=self.root/"supplement"
        seal=panel.stage(self.work,spec)
        now=self.cut-timedelta(hours=1)
        status=self.root/"execution-v2/status.json"
        record=dict(at=now.timestamp(),registration=seal,mode="presentation",reason="Residual only",
                    active=1,residual=3,generic=0,eta=now.timestamp()+80)
        with patch.object(panel,"validate_registration"),patch.object(summary,"collect") as check:
            cards,text=display.supplementary(self.work,now)
            self.assertIn("Deferred",text)
            self.assertEqual(cards[0]["status"],"pending")
            check.assert_not_called()
            atomic(status,record)
            with closing(sqlite3.connect(base/"work.sqlite")) as db:
                db.execute("UPDATE batches SET status='done' WHERE id=(SELECT min(id) FROM batches)")
                db.commit()
            check.side_effect=Hold("Rejected")
            cards,text=display.supplementary(self.work,now)
            for label in ("Scoring","1 active","ETA","16 of 448","Tables withheld","27 batches remaining"):
                self.assertIn(label,text)
            self.assertIn("1 of 28",cards[0]["note"])
            self.assertEqual(cards[0]["rows"],[])
            self.assertTrue(cards[0]["title"].startswith(panel.LABEL))
            self.assertIn("stale",display.supplementary(self.work,now+timedelta(minutes=4))[1])
            for changes in (dict(registration="other"), dict(generic=1), dict(active=22), dict(mode="test")):
                atomic(status,dict(record,**changes))
                self.assertIn("unknown",display.supplementary(self.work,now)[1])
            atomic(status,dict(record,active=0,mode="protected-only",eta=None))
            self.assertIn("Protected only",display.supplementary(self.work,now)[1])

    def test_verified_before_freeze_then_separate_updates(self):
        for cut in freeze.CUTS:
            tick=cut-timedelta(minutes=15)
            result=display.refresh(self.work,tick)
            page,proof,_=freeze._paths(self.root,cut)
            self.assertEqual(result["frozen"],page.name)
            self.assertEqual(sha(page),data(proof)["html"])
            self.assertEqual(data(proof)["attempt"],1)
            self.assertLess(data(proof)["verified_at"],cut.timestamp())
            if cut==self.cut:
                index=sha(self.root/"index.html")
                self.assertEqual(sha(page),index)
                display.refresh(self.work,tick+timedelta(minutes=6))
                self.assertEqual(sha(self.root/"index.html"),index)
        self.assertEqual(sha(self.root/"index.html"),index)
        self.assertNotEqual(sha(self.root/"research/index.html"),index)
        self.assertTrue(display.refresh(self.work,freeze.CUTS[-1])["closed"])
        for row in freeze.outcomes(self.root,freeze.CUTS[-1]).values():
            self.assertEqual(row["status"],"verified")
        self.page.write_bytes(b"bad page")
        self.assertIn("damaged",freeze.outcomes(self.root,self.cut)[self.cut.isoformat()]["status"])

    def test_partial_render_fails_then_success(self):
        display.refresh(self.work,self.tick-timedelta(minutes=1))
        previous=sha(self.root/"index.html")
        with patch.object(display,"html",return_value=b"<!doctype html>"), self.assertRaises(Hold):
            display.refresh(self.work,self.tick)
        self.assertFalse(self.proof.exists())
        self.assertEqual(previous,sha(self.root/"index.html"))
        display.refresh(self.work,self.tick+timedelta(minutes=1))
        self.assertEqual(data(self.proof)["attempt"],2)
        self.assertNotEqual(previous,sha(self.page))

    def test_bounded_retries_then_explicit_missing(self):
        display.refresh(self.work,self.tick-timedelta(minutes=8))
        with patch.object(display,"html",side_effect=OSError("Injected full disk")):
            for i in range(freeze.MAX_TRIES):
                with self.assertRaises(OSError):
                    display.refresh(self.work,self.tick+timedelta(minutes=i))
        display.refresh(self.work,self.tick+timedelta(minutes=8))
        self.assertFalse(self.proof.exists())
        self.assertEqual(len(data(self.journal)),freeze.MAX_TRIES)
        late=display.refresh(self.work,self.cut)
        self.assertIn("30 Dec 18:00",late["warning"])
        self.assertFalse(self.page.exists())
        self.assertIn("missed",freeze.outcomes(self.root,self.cut)[self.cut.isoformat()]["status"])

    def test_deadline_and_revocation_during_refresh(self):
        with patch.object(freeze,"datetime") as clock:
            clock.now.side_effect=[self.tick,self.cut]
            with self.assertRaisesRegex(Hold,"exceeded cutoff"):
                display.refresh(self.work)
        self.assertFalse(self.proof.exists())
        doc=display.packet(self.work,self.tick)
        doc["blocks"].append(dict(next(x for x in doc["blocks"] if x["status"]=="historical"),status="verified"))
        with patch.object(freeze,"science",side_effect=[("a","b"),("a","c")]),\
                self.assertRaisesRegex(Hold,"Authorization revoked"):
            freeze.refresh(self.work,lambda w,t:doc,display.html,self.tick)
        self.assertFalse(self.proof.exists())

    def test_measured_refresh_reserve(self):
        expected=self.cut.timestamp()-30*60
        self.assertEqual(freeze.scoring_stop(self.root),expected)
        atomic(self.root/"refresh-cost.json",{"peak_seconds":400})
        self.assertLess(freeze.scoring_stop(self.root),expected)
        atomic(self.root/"refresh-cost.json",{"peak_seconds":-1})
        with self.assertRaises(Hold):
            freeze.scoring_stop(self.root)

    def test_timer_drop_in_fixture_and_rollback(self):
        """Stub every systemctl command inside a copy. Never target a real user manager."""
        name="olympics-presentation-evidence"
        units=self.work/".config/systemd/user"
        units.mkdir(parents=True)
        script=self.work/"copy/extras/presentation_evidence/install.sh"
        script.parent.mkdir(parents=True)
        calls=self.work/"calls"
        stub=self.work/"stub"
        stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$HOME/calls"\n')
        stub.chmod(0o700)
        script.write_text(Path(__file__).with_name("install.sh").read_text().replace("systemctl ",str(stub)+" "))
        self.assertNotIn("systemctl ",script.read_text())
        env=dict(os.environ,HOME=str(self.work),DBUS_SESSION_BUS_ADDRESS="unix:path=/nonexistent")
        def run(action):
            return subprocess.run(["bash",str(script),action],env=env,capture_output=True)
        files={name+".service":f"""[Unit]
ConditionPathExists=!{self.root}/sealed
[Service]
Type=oneshot
CPUQuota=5%
CPUWeight=idle
Nice=19
IOSchedulingClass=idle
ExecStart=/usr/bin/python3 -B -m presentation_evidence refresh
""",name+".timer":f"[Timer]\nUnit={name}.service\nOnUnitActiveSec=10min\n"}
        for file,text in files.items():
            (units/file).write_text(text)
        atomic(self.root/"index.html",b"current")
        self.assertNotEqual(run("install").returncode,0)
        self.assertFalse(calls.exists())
        atomic(self.root/"supplement/registration.sha256",b"seal")
        self.assertEqual(run("install").returncode,0)
        targets=[units/(f+".d/80-presentation-refresh-v2.conf") for f in files]
        self.assertIn("WorkingDirectory="+str(script.parents[1]),targets[0].read_text())
        self.assertIn("17:00,30,45,51,56",targets[1].read_text())
        self.assertEqual(run("rollback").returncode,0)
        self.assertFalse(any(t.exists() for t in targets))
        self.assertEqual({f:(units/f).read_text() for f in files},files)
        self.assertEqual(calls.read_text().splitlines(),[
            "--user daemon-reload",f"--user restart {name}.timer",f"--user is-active {name}.timer"]*2)
