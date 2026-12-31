"""Test future registration through a previously open, disposable scheduler connection."""
import contextlib
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

from . import dispatch, followups as f
from .safety import LOCAL, VERSION, Hold, atomic, digest, readonly, sha
from .test_isolation import load


class OptionalTraining(unittest.TestCase):
    def setUp(self):
        self.workspace=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local=self.workspace/LOCAL
        self.common=self.local/VERSION/"common"
        self.src=Path(os.environ.get("CORRECTION_SRC",Path(__file__).resolve().parents[3]/
                        "rl-correction413/extras/correction"))
        if not (self.src/"ledger.py").is_file():
            self.skipTest("Reviewed scheduler checkout required")
        env=dict(time=time,sqlite3=sqlite3,uuid=uuid,contextlib=contextlib,json=json,
                 LOCAL=self.local,TRAIN_END=1e20,CLOSE=1e20)
        load(self.src,env,"ledger","DDL Board")
        load(self.src,env,"provenance","check")
        load(self.src,env,"admission","VIEW refresh install change")
        self.env=env
        self.board=env["Board"](self.local)
        self.db=self.enterContext(closing(self.board.db))
        env["install"](self.board)
        self.db.execute("UPDATE r41_arm SET build=?",(f.BUILD,))
        self.db.execute("UPDATE r41_permit SET science='sc',matrix='mat',delivery='pub'")
        self.old=f.schema(self.db)[0]
        self.enterContext(patch.object(f,"BASE",self.old))
        self.session=self.enterContext(closing(sqlite3.connect(self.local/"work.sqlite",
                                   timeout=0,isolation_level=None)))
        self.certificate=f.authority(self.db)

    def register(self):
        with self.board.transaction():
            self.board.add("conditional","branch-start",55,{},f.DEPS)

    def finish(self,key,kind="fixture",result=None):
        self.board.add(key,kind,2,{})
        path=self.local/"receipts"/(hashlib.sha256(key.encode()).hexdigest()+".json")
        atomic(path,dict(task=key,token=key,result=result or {}))
        self.db.execute("UPDATE task SET status='done',token=?,receipt=? WHERE id=?",(key,sha(path),key))

    def route(self):
        route={"arms":["test"],"source":"test"}
        arms=[[{"id":"new configuration","parent":"parent","lr":0.001}]]
        atomic(self.common/"route.json",route)
        atomic(self.common/"additional.json",arms)
        atomic(self.common.parent/"protocol.json",{})
        self.finish("spacing/complete","branch-ready",route)
        self.finish("final-routing","branch-plan",dict(arms=arms,source="development only"))
        for k in f.DEPS-{"spacing/complete"}:
            self.finish(k)

    def test_cached_scheduler_dynamic_registration_revocation_and_rollback(self):
        self.route()
        self.assertEqual(self.board.eligible(100),[])
        self.assertIsNone(self.board.claim("conditional"))
        f.apply(self.session,expected=self.certificate)
        self.register()
        self.register()
        self.assertEqual(f.status(self.db),f.STATUS)
        f.apply(self.session,expected=self.certificate)
        for grant in (None,"sc"):
            self.env["change"](self.board,"science",grant)
            self.db.execute("UPDATE task SET status='ready' WHERE id='conditional'")
            self.assertEqual(self.board.eligible(100),[])
            self.assertIsNone(self.board.claim("conditional"))
            self.assertEqual(f.status(self.db),f.STATUS)
        self.assertEqual(f.authority(self.db),self.certificate)
        self.assertFalse(self.db.execute("SELECT * FROM attempt").fetchall())
        with closing(sqlite3.connect(self.local/"work.sqlite")) as recovered:
            self.assertEqual(f.status(recovered),f.STATUS)
            self.assertEqual(f.schema(recovered),(self.old,f.RULES))
        self.assertEqual(dispatch.closed(self.workspace),(1,True,False))
        saved=f.observe(self.workspace)
        self.assertEqual(saved["agenda"]["blocks"],1)
        self.assertEqual(dispatch.closed(self.workspace),(0,True,True))
        self.board.add("other","fit",5,{})
        self.assertEqual(dispatch.closed(self.workspace),(2,True,False))
        self.assertEqual([r['id'] for r in self.board.eligible(100)],["other"])
        f.apply(self.session,remove=True,expected=self.certificate)
        self.assertEqual(f.schema(self.db),(self.old,{}))
        self.assertEqual(f.status(self.db),"ready")
        self.assertTrue(self.board.claim("conditional"))
        self.assertEqual(f.authority(self.db),self.certificate)

    def test_admission_and_critic_depth_unaffected(self):
        f.apply(self.session,expected=self.certificate)
        self.register()
        kinds=["branch-gap","branch-route","branch-ready","branch-plan","fit","measure",
               "confirm","complete","report-end","depth","seal","publish"]
        self.db.execute("UPDATE r412_cost SET ready='actual-cost' WHERE k=1")
        self.db.execute("INSERT OR IGNORE INTO r412_cost VALUES(1,'actual-cost')")
        for k in kinds:
            self.board.add("test/"+k,k,1,{"stage":"III"})
        self.assertEqual({r["kind"] for r in self.board.eligible(100)},set(kinds))
        self.env["change"](self.board,"science",None)
        self.assertIsNone(self.board.claim("test/confirm"))
        self.assertTrue(self.board.claim("test/branch-plan"))
        self.env["change"](self.board,"science","sc")
        for k in set(kinds)-{"branch-plan"}:
            self.assertTrue(self.board.claim("test/"+k),k)
        self.assertIsNone(self.board.claim("conditional"))
        self.assertEqual(f.status(self.db),f.STATUS)

    def test_unregistered_adjacent_dependency_or_tampering_never_releases(self):
        self.route()
        self.register()
        f.apply(self.session)
        f.observe(self.workspace)
        self.assertTrue(f.parked(self.workspace,self.db))
        atomic(self.common/"additional.json",[])
        with self.assertRaises(Hold):
            f.observe(self.workspace)
        with self.assertRaises(Hold):
            dispatch.closed(self.workspace)
        self.db.execute("DELETE FROM needs WHERE id='conditional' AND dep='spacing/complete'")
        with self.assertRaises(Hold):
            f.status(self.db)

    def test_attempted_entry_never_changed(self):
        self.route()
        self.register()
        token=self.board.claim("conditional")
        self.assertTrue(token)
        for i in range(2):
            with self.assertRaises(Hold):
                f.apply(self.session)
            self.assertEqual(f.schema(self.session),(self.old,{}))
            if not i:
                self.board.end(token,"yield")
        self.assertEqual(f.authority(self.session),self.certificate)

    def test_writer_busy_or_foreign_rule_or_authority_fails_closed(self):
        with self.board.transaction(),self.assertRaises(sqlite3.OperationalError):
            f.apply(self.session)
        with self.assertRaises(Hold):
            f.apply(self.session,expected=("other",))
        self.db.execute(f.KEEP)
        with self.assertRaises(Hold):
            f.apply(self.session)
        self.assertEqual(f.schema(self.db)[1],{f.KEEP.split()[2]:f.KEEP})
        self.assertEqual(f.authority(self.session),self.certificate)

    def test_active_ledger_copy_only(self):
        local=Path(__file__).resolve().parents[3]/LOCAL
        if not (local/"work.sqlite").is_file():
            self.skipTest("Private deployment required")
        with closing(readonly(local/"work.sqlite")) as source, \
             closing(sqlite3.connect(":memory:",isolation_level=None)) as copy:
            source.backup(copy)
            base,existing=f.schema(copy)
            self.assertEqual(base,"40549f7532113a1f543118de4c6c7ec249a8f645d107cf8182fb06a8d55fddcc")
            self.enterContext(patch.object(f,"BASE",base))
            self.assertIn(existing,({},f.RULES))
            if copy.execute("SELECT 1 FROM task WHERE id='conditional'").fetchone():
                self.assertEqual(f.status(copy),f.STATUS)
                return
            def snapshot():
                return {table:digest(copy.execute("SELECT * FROM "+table+" ORDER BY rowid").fetchall())
                        for table in ("task","needs","attempt","r41_arm","r41_permit","r412_cost")}
            orig=snapshot()
            f.apply(copy,expected=f.authority(copy))
            self.assertEqual(snapshot(),orig)
            b=self.env["Board"].__new__(self.env["Board"])
            b.root,b.db=self.local,copy
            copy.row_factory=sqlite3.Row
            b.add("conditional","branch-start",55,{},f.DEPS)
            self.assertEqual(f.status(copy),f.STATUS)
            self.env["refresh"](copy)
            self.assertIsNone(b.claim("conditional"))
            f.apply(copy,remove=True)
            self.assertEqual(f.status(copy),"ready")
