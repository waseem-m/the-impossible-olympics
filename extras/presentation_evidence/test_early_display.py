"""Private early computation cannot surface in presentation tables or freezes."""
from contextlib import closing
from datetime import timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from . import display, freeze, handover, panel, summary
from .safety import Hold, data


class EarlyDisplayTests(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root=self.work/"rl-presentation-local"
        self.tick=freeze.CUTS[0]-timedelta(minutes=10)
        self.page,self.proof,_=freeze._paths(self.root,freeze.CUTS[0])
        spec=dict(roster={"entries":[dict(id="A",priority=1)]},panel=panel.cases(),
                  protocol="fixed-distance-v2",revision="presentation-v1",
                  comparisons=[dict(pairs=[["A","A"]],name="demo",role="deployment")],
                  budget=dict(deployments=1,races=448,batches=28))
        seal=panel.stage(self.work,spec)
        with closing(sqlite3.connect(self.root/"supplement/work.sqlite")) as db:
            db.execute("UPDATE batches SET status='done'")
            db.commit()
        self.enterContext(patch.object(panel,"validate_registration"))
        self.enterContext(patch.object(freeze,"science",return_value=("build","science")))
        self.rows=self.enterContext(patch.object(summary,"collect",return_value=[dict(
            title=f"{panel.LABEL} · demo · fixed-distance-v2 · presentation-v1",
            status="supplementary",priority=3,columns=["Metric"],rows=[["private-value"]],
            sources=[seal])]))
        self.authority=dict(build="build",receipt="receipt",proof="verified",delivery="gates")

    def test_early_panel_only_counts_before_release(self):
        result=display.refresh(self.work,self.tick)
        self.rows.assert_not_called()
        self.assertIn("448 of 448 races committed",result["supplement"])
        self.assertIn("Tables withheld",result["supplement"])
        self.assertNotIn("supplementary",result["blocks"])
        for file in (self.page,self.root/"summary.json",self.root/"index.html"):
            self.assertNotIn(b"private-value",file.read_bytes())

    def test_early_panel_rechecks_release_after_aggregation(self):
        with patch.object(handover,"release",side_effect=[self.authority, Hold("revoked")]):
            cards,text=display.supplementary(self.work,self.tick)
        self.assertEqual(cards[0]["status"],"pending")
        self.assertIn("Tables withheld",text)

    def test_early_panel_rechecks_before_freeze(self):
        with patch.object(handover,"release",return_value=self.authority) as release:
            def revoke(doc):
                release.return_value=dict(self.authority,proof="changed")
                return display.html(doc)
            with self.assertRaises(Hold):
                freeze.refresh(self.work,display.packet,revoke,self.tick)
            self.assertFalse(self.proof.exists())
            self.assertFalse((self.root/"index.html").exists())
            release.return_value=self.authority
            report=display.refresh(self.work,self.tick)
        self.assertEqual(report["blocks"]["supplementary"],1)
        self.assertEqual(data(self.proof)["supplement_release"],self.authority)
        self.assertIn(b"private-value",self.page.read_bytes())
