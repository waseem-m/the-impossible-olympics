"""Private fixtures only. No training imports, launches, or real permission writes."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import display, panel, safety, summary
from .safety import Hold, atomic, data, digest, sha


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name).resolve()
        self.base=self.work/"rl-presentation-local/supplement"
        self.spec=dict(roster={"entries":[dict(id="actor",priority=1)]},
                       panel=panel.cases(),budget={"batches":28})
        self.seal=panel.stage(self.work,self.spec)

    def state(self):
        with closing(sqlite3.connect(self.base/"work.sqlite")) as db:
            return db.execute("SELECT id,status,token FROM batches ORDER BY id").fetchall()

    def test_private_freeze(self):
        before=self.state()
        self.assertEqual(panel.stage(self.work,self.spec),self.seal)
        with self.assertRaises(Hold):
            panel.stage(self.work,dict(self.spec,extra=True))
        with self.assertRaises(Hold):
            panel.Batch(self.work,panel.Deferred())
        self.assertEqual(self.state(),before)
        self.assertFalse((self.work/safety.LOCAL).exists())

    def test_disjoint(self):
        panel.disjoint(panel.cases(),[10,20])
        for k in (panel.FIRST,panel.FIRST+panel.SECOND,panel.FIRST-panel.SECOND):
            with self.assertRaises(Hold):
                panel.disjoint(panel.cases(),[k])
        for k in (1,panel.FIRST+1,2**55):
            items=panel.cases()
            items[0]["key"]=k
            with self.assertRaises(Hold):
                panel.disjoint(items,[])

    def test_capacity_only_vetoes(self):
        now=1798440000
        base=dict(at=now,blocked=[],health=True,slower={"all":now+5000},phase="normal")
        grant=dict(at=now,healthy=True,corrected=15,visual=1,critic_requested=3,
                   generic=1,generic_budget=2,usage={"projected":0})
        def safe(change,space=(40,40),**status):
            panel.capacity(self.work,dict(base,**status),dict(grant,**change),now,
                           space[0]<<30,space[1]<<30,250<<20)
        safe({})
        for x in (dict(visual=2),dict(critic_requested=4),dict(corrected=16),
                  dict(at=now-20),dict(generic_budget=1),dict(healthy=False),
                  dict(usage={"projected":14<<30})):
            with self.assertRaises(Hold):
                safe(x)
        for space in ((25,60),(29,60),(60,21),(60,24)):
            with self.assertRaises(Hold):
                safe({},space)
        for state in (dict(slower={"all":1798610000}),dict(blocked=["hold"]),dict(health=False)):
            with self.assertRaises(Hold):
                safe({},**state)

    def test_revocation_retry_recovery_and_ownership(self):
        lease=Mock(registration=self.seal)
        batch=panel.Batch(self.work,lease)
        with patch.object(batch,"resources"),patch.object(panel,"validate_registration"),\
                patch.object(panel,"science",return_value=("a","permit")) as gate:
            before=self.state()
            gate.side_effect=[("a","permit"),("a","permit"),Hold("revoked")]
            with self.assertRaises(Hold):
                batch.claim()
            self.assertEqual(before,self.state())
            gate.side_effect=None
            job=batch.claim()
            other=batch.claim()
            self.assertNotEqual(job["id"],other["id"])
            before=self.state()
            gate.side_effect=Hold("revoked")
            for action in (lambda:batch.recover(job["id"],job["token"]),batch.claim,
                           lambda:batch.finish(job,[])):
                with self.assertRaises(Hold):
                    action()
            self.assertEqual(before,self.state())
            gate.side_effect=None
            with self.assertRaises(Hold):
                batch.recover(job["id"],"foreign token")
            batch.recover(job["id"],job["token"])
            retry=batch.claim()
            self.assertEqual(job["id"],retry["id"])
            self.assertNotEqual(job["token"],retry["token"])
            with self.assertRaises(Hold):
                batch.finish(job,panel.cases()[:16])
            with self.assertRaises(Hold):
                batch.finish(retry,panel.cases()[:15])
            batch.finish(retry,panel.cases()[:16])
            self.assertEqual(sum(s=="done" for i,s,t in self.state()),1)
            gate.return_value=("b","new")
            with self.assertRaises(Hold):
                batch.claim()

    def test_current_permission_binding(self):
        local=self.work/safety.LOCAL
        home=local/"r41"
        cfg={"all":True}
        for item,key in (("protocol","protocol"),("lineage","lineage"),("gates","prior_gates")):
            f=local/safety.VERSION/(item+".json")
            atomic(f,{})
            cfg[key]=sha(f)
        atomic(home/"active.json",cfg)
        build=sha(home/"active.json")
        results={g:{} for g in safety.SECTIONS}
        code=digest([build,results])
        atomic(home/"science.json",dict(build=build,results=results,permit=code))
        atomic(home/"status41.json",dict(at=10,science=code))
        with closing(sqlite3.connect(local/"work.sqlite")) as db, db:
            for table,col,value in (("r41_arm","build",build),("r41_permit","science",code)):
                db.execute(f"CREATE TABLE {table}(k INTEGER,{col} TEXT)")
                db.execute(f"INSERT INTO {table} VALUES(1,?)",(value,))
        with self.assertRaises(Hold):
            safety.science(self.work,now=11,full=False)  # Missing signed gate jobs
        with patch.object(safety,"_checks"):
            self.assertEqual(safety.science(self.work,now=11,full=False),(build,code))
            with self.assertRaises(Hold):
                safety.science(self.work,now=610,full=False)
            with patch.object(safety,"_binding",side_effect=[(build,code),(build,None)]):
                with self.assertRaises(Hold):
                    safety.science(self.work,now=11,full=False)
            atomic(home/"active.json",dict(cfg,changed=True))
            with self.assertRaises(Hold):
                safety.science(self.work,now=11,full=False)

    def test_no_incomplete_cards_or_early_access(self):
        with patch.object(display,"science",side_effect=Hold("pending")),\
                patch.object(display.official,"collect") as aggregate:
            rows,msg=display.corrected(self.work)
            self.assertTrue(all(c["status"]=="pending" for c in rows))
            aggregate.assert_not_called()
        with patch.object(display,"science",side_effect=[("a","valid"),("a",None)]),\
                patch.object(display.official,"collect",return_value=[{"status":"verified"}]):
            rows,msg=display.corrected(self.work)
            self.assertTrue(all(c["status"]=="pending" for c in rows))

    def test_conditional_speed(self):
        a=[dict(key=i,tier="hard",start=i+1,physics="p",distance=24,metres=24,
                layout=[[1,2]],finish=True,time=4) for i in range(32)]
        for n in (19,20):
            b=[dict(row,time=6 if i<n else None,finish=i<n,failure=None if i<n else "fall")
               for i,row in enumerate(a)]
            self.assertEqual(summary.metrics(a,b)[5:7],[n,2 if n==20 else None])
        b[0]["start"]=7
        with self.assertRaises(Hold):
            summary.metrics(a,b)

    def test_offline_and_cuts(self):
        root=self.work/"rl-presentation-local"
        first=display.CUTS[0]
        out=display.refresh(self.work,first.replace(hour=17))
        raw=(root/"index.html").read_bytes()
        self.assertEqual(out["html"],sha(root/"index.html"))
        self.assertNotIn(b"__PACKET__",raw)
        d=data(root/"summary.json")
        self.assertEqual(sum(bool(x.get("story")) for x in d["blocks"]),3)
        self.assertNotIn("academy",str(d).lower())
        self.assertTrue(all(x["status"]!="verified" for x in d["blocks"]))
        self.assertNotIn(b"</script><bad>",display.html(dict(d,time="</script><bad>")))
        display.refresh(self.work,first.replace(hour=17,minute=45))
        raw=(root/"index.html").read_bytes()
        display.refresh(self.work,first.replace(hour=19))
        self.assertEqual(raw,(root/"snapshots/20261229-1800.html").read_bytes())
        display.refresh(self.work,display.CUTS[-1])
        self.assertTrue((root/"sealed").exists())
