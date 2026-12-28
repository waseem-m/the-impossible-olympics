"""Failures are local to the retrospective evaluation and cannot open a new authority."""
from contextlib import closing
import fcntl
from pathlib import Path
import sqlite3
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import arena, endpoint as ep, endpoint_control as control, endpoint_worker as worker, freeze
from .safety import Hold, atomic, digest, encode, sha


class EndpointSafety(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ctrl, self.pop = arena.folders(self.work)
        self.out = ep.directory(self.work)
        self.base = self.ctrl.parent
        self.ctrl.mkdir(parents=True)
        self.pop.mkdir()
        self.out.mkdir()
        (self.out/"authorization").mkdir()
        atomic(self.work/"rl-distill-hpo-local/capacity/sd-finished", b"")

    def test_endpoint_refresh_and_evidence_readback(self):
        now = time.time()
        cards = [dict(title=f"Supplementary matched evaluation · group {i} · race · v1",
                      columns=["ID"],rows=[[i]],sources=["fixture"],status="supplementary")
                 for i in range(12)]
        blocks = [dict(card,supplement=True,version="race · v1") for card in reversed(cards)]
        blocks += [dict(status="historical",columns=["A"],rows=[[i]],sources=["archive"],
                        version="v1") for i in range(5)]
        doc = dict(blocks=blocks)
        page = (b'<!doctype html><script type="application/json" id="packet">'+
                encode(dict(doc,images={})) + b'</script><script>render();</script></html>')
        atomic(self.base/"summary.json",doc)
        atomic(self.base/"index.html",page)
        atomic(self.base/"supplement/registration.json",dict(protocol="race",revision="v1"))
        atomic(self.ctrl/ep.PANEL,dict(at=now-3,packets="packets"))
        stamp = dict(at=now-2,verified_at=now-1,blocks={"supplementary":12},
                     html=sha(self.base/"index.html"),content=digest(blocks))
        def review(**changes):
            atomic(self.base/"status.json",dict(stamp,**changes))
            return worker.review_panel(self.work,lambda:None)
        with patch.object(worker.scoring,"verify",return_value={"registration":worker.scoring.REGISTRATION}), \
                patch.object(ep,"inventory",return_value="packets"), \
                patch.object(worker.summary,"collect",side_effect=lambda *_:[dict(c) for c in cards]):
            self.assertEqual(review()["cohorts"],12)
            for changes in (dict(at=now-4),dict(blocks={"supplementary":11}),dict(content="invalid"),
                            dict(html="invalid"),dict(verified_at=now+60)):
                with self.assertRaises(Hold):
                    review(**changes)
            cards[0]["rows"]=[[99]]
            with self.assertRaises(Hold):
                review()

    def test_endpoint_early_restore_and_freeze_veto(self):
        # Same inode, correct content, wrong restoration cause.
        with closing(sqlite3.connect(self.pop/"board.sqlite")) as db:
            db.execute("CREATE TABLE jobs(id,status)")
        now=freeze.CUTS[0].timestamp()-3600
        switch=self.pop/"enabled"
        switch.write_text(f"{arena.END}\n")
        with patch.object(ep.time,"time",return_value=now+1):
            arena.hold(self.work,now,True)
            self.assertTrue(arena.restore(self.work,"Scoring disabled"))
            with self.assertRaises(Hold):
                ep.restored(self.work,dict(at=now+.5))
        self.assertTrue(switch.exists())
        ep.veto(self.work,now)
        for when in (freeze.CUTS[0].timestamp()-899,freeze.CUTS[1].timestamp(),
                     arena.RETURN_BY,arena.END):
            with self.assertRaises(Hold):
                ep.veto(self.work,when)
        for marker in (self.out/"withdrawn",self.ctrl/"terminal.json",self.ctrl/"protected-only",
                       self.out/"protected-only",self.work/ep.LOCAL/"hold"):
            atomic(marker,b"")
            with self.assertRaises(Hold):
                ep.veto(self.work,now)
            self.assertTrue(marker.exists())
            marker.unlink()

    def test_endpoint_dashboard_never_waits_on_leases(self):
        with closing(sqlite3.connect(self.pop/"board.sqlite")) as db:
            db.executescript("CREATE TABLE jobs(id,status); CREATE TABLE refs(job);")
        with (self.base/"refresh.lock").open("w") as handle:
            control.idle(self.work)
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(Hold):
                control.idle(self.work)
        control.idle(self.work)

    def test_endpoint_failed_verifier_not_authorized(self):
        pool=control.Pool(self.work)
        pool.stage="review"
        token="a"*32
        proposal=self.out/"authorization"/(token+".json")
        atomic(proposal,dict(token=token,worker=pool.owner))
        pool.children[token]=(SimpleNamespace(poll=lambda:1),[0,"",""],True)
        pool.collect()
        self.assertEqual(pool.failures,1)
        self.assertFalse(pool.children)
        self.assertTrue(proposal.is_file())
        self.assertFalse((self.out/"authorization/review.json").exists())

    def test_endpoint_report_commit_readback(self):
        lease=SimpleNamespace(workspace=self.work,validate=lambda:True)
        spec=dict(original_packets="verified fixture")
        atomic(self.out/"authorization/trial.json",dict(approved=True))
        report=self.out/"reports/1"
        report.mkdir(parents=True)
        rows={"x":{24:[],48:[]}}
        files={}
        for f in ["index.html","races.csv","verification.json",*[str(j)+ext
                  for j in range(6) for ext in (".png",".svg")]]:
            atomic(report/f,b"test")
            files[f]=sha(report/f)
        cases={"x":dict(A=rows["x"],B=rows["x"],C=rows["x"])}
        proof=dict(registration=digest(spec),original_packets=spec["original_packets"],
                   authority=sha(self.out/"authorization/trial.json"),rows=digest(cases),group=0,
                   summary=dict(checkpoints=1,matched_rows=1056,races=352,cells=6,contrasts=18,files=files))
        atomic(report/"verified.json",proof)
        with patch.object(worker.ledger,"read_group",return_value=rows), \
                patch.object(worker.inputs,"reference",return_value=[]), \
                patch.object(worker.ledger,"acknowledge") as commit:
            worker.report(lease,spec,0)
            commit.assert_called_once()
            atomic(report/"races.csv",b"corrupted")
            with self.assertRaises(Hold):
                worker.report(lease,spec,0)
            commit.assert_called_once()
