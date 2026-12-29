"""Private grants and real scoring transactions with disposable courses."""
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import multiprocessing
import os
import sqlite3
import tempfile
import time
import unittest

from . import dispatch, first_batch, leases, scoring, worker_v2, simulation_fixture
from .safety import LOCAL, Hold, atomic, data, sha
from .test_scoring import disposable

SPACE=60*leases.GIB


def signal(now):
    return dict(generic=0,generic_budget=0,at=now,healthy=True,visual=0,corrected=0,target=0,
                count=0,critic_requested=0,supplementary=0,
                usage=dict(memory=16*leases.GIB,temperature=64,projected=1,local=SPACE,shared=SPACE))


def ready(now):
    return dict(at=now,health=True,blocked=[],slower=dict(all=now),phase="mandatory studies verified")


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local=self.work/LOCAL
        self.root=leases.directory(self.work)
        self.seal=self.enterContext(disposable(self.work))
        self.permit=["build","permit"]
        self.now=time.time()
        atomic(self.local/"status.json",ready(self.now))
        atomic(self.local/"r41/status41.json",dict(at=self.now,science="permit"))
        self.enterContext(patch.object(leases,"_binding",return_value=self.permit))
        self.enterContext(patch.object(Path,"is_mount",return_value=True))
        self.enterContext(patch.object(leases.shutil,"disk_usage",return_value=SimpleNamespace(free=SPACE)))
        self.enterContext(patch("presentation_evidence.freeze.scoring_stop",return_value=self.now+1000))
        atomic(self.root/"approved.json",dict(registration=self.seal,permission=self.permit))
        self.pool=leases.Pool(self.work,self.seal,sha(self.root/"approved.json"))
        self.pool.stage=first_batch.stage(self.work,self.root)
        self.child=SimpleNamespace(pid=os.getpid(),poll=lambda:None)
        self.db=self.enterContext(closing(sqlite3.connect(self.root.parent/"supplement/work.sqlite")))

    def grant(self):
        self.pool.renew(1,self.permit,time.time(),lambda key:self.child)
        row=dispatch.grant_view(dict(signal(time.time()),pid=os.getpid()),self.pool.epoch,1)
        atomic(self.local/"grant.json",row)
        return leases.Lease(self.work,next(iter(self.pool.children)))

    def complete_trial(self):
        # Linux worker with the disposable fixture's stateless judge. Exercise
        # actual lease IDs, SQLite commit, OS exit, reap and grant settlement.
        children=[]
        (self.root/"beats").mkdir()
        def launch(key):
            def run():
                raise SystemExit(worker_v2.run(self.work,key))
            proc=multiprocessing.get_context("fork").Process(target=run)
            proc.start()
            children.append(proc)
            return SimpleNamespace(pid=proc.pid,poll=lambda:proc.exitcode)
        self.pool.renew(21,self.permit,time.time(),launch)
        self.assertEqual(len(children),1)
        row=dispatch.grant_view(dict(signal(time.time()),pid=os.getpid()),self.pool.epoch,1)
        atomic(self.local/"grant.json",row)
        children[0].join(15)
        self.assertEqual(children[0].exitcode,0)
        children[0].close()
        self.assertEqual(dispatch.remaining(self.work),2267)
        self.assertEqual(first_batch.stage(self.work,self.root),"drain")
        # Model a dispatcher restart after the worker committed its packet.
        self.pool=leases.Pool(self.work,self.seal,sha(self.root/"approved.json"))
        self.pool.stage=first_batch.stage(self.work,self.root)
        self.pool.renew(21,self.permit,time.time(),lambda _:self.fail("duplicate trial"))
        atomic(self.local/"grant.json",dict(row,supplementary=0,epoch=self.pool.epoch))

    def test_real_first_receipt_restart_then_scale(self):
        self.complete_trial()
        self.pool.stage=first_batch.stage(self.work,self.root)
        self.assertEqual(self.pool.stage,"full")
        proof=data(self.root/"first-verified.json")
        self.assertEqual(proof["batch"],self.db.execute(
            "SELECT id FROM batches WHERE status='done'").fetchone()[0])
        self.pool.renew(2,self.permit,time.time(),lambda _:self.child)
        self.assertEqual(len(self.pool.children),2)
        self.assertEqual(first_batch.stage(self.work,self.root),"full")
        self.assertEqual(dispatch.remaining(self.work),2267)
        atomic(self.root/"approved.json",dict(registration=self.seal,permission=["new","grant"]))
        with self.assertRaisesRegex(Hold,"Stale trial"):
            first_batch.stage(self.work,self.root)

    def test_corrupt_trial_cannot_scale(self):
        self.complete_trial()
        packet=self.db.execute("SELECT packet FROM batches WHERE status='done'").fetchone()[0]
        receipt=self.root.parent/"supplement/receipts"/(packet+".json")
        bad=data(receipt)
        bad["rows"][0]["time"]=1234.
        atomic(receipt,bad)
        with self.assertRaisesRegex(Hold,"Changed first receipt"):
            first_batch.stage(self.work,self.root)
        # Even a recomputed content hash must fail independent adjudication.
        new=sha(receipt)
        atomic(receipt.with_name(new+".json"),bad)
        with self.db:
            self.db.execute("UPDATE batches SET packet=? WHERE status='done'",(new,))
        with self.assertRaisesRegex(Hold,"Trial finish"):
            first_batch.stage(self.work,self.root)
        self.assertFalse((self.root/"first-verified.json").exists())
        self.assertEqual(dispatch.remaining(self.work),2267)

    def test_trial_adjudication_and_nominal_cat_timing(self):
        registration=data(self.root.parent/"supplement/registration.json")
        rows=[dict(c, distance=110,metres=45,finish=False,failure="fall",time=None,physics="fixture",
                   sections=[],start="fixture",dt=.01,elapsed=2.,fall_onset=190,fall_confirmation=200)
              for c in registration["panel"][:16]]
        rows[0].update(failure="progressing_timeout", elapsed=40,fall_onset=None,fall_confirmation=None)
        first_batch._validate_rows(rows,registration)
        rows[1]["fall_onset"] += 1
        with self.assertRaisesRegex(Hold,"Trial fall"):
            first_batch._validate_rows(rows,registration)

    def test_restricted_scope_required_on_partial_recovery_and_commit(self):
        worker=self.grant()
        task=scoring.ResidualBatch(self.work,worker)
        job=task.claim()
        with self.assertRaisesRegex(Hold,"Outside restricted"):
            task.progress(dict(job,id="another"))
        marker=self.root/"first-trial.json"
        atomic(marker,dict(data(marker),batch="wrong"))
        with self.assertRaisesRegex(Hold,"Changed authorization"):
            task.progress(job)
        with self.assertRaisesRegex(Hold,"First authorization changed"):
            first_batch.stage(self.work,self.root)

    def test_zero_generic_real_residual_and_revocations(self):
        worker=self.grant()
        self.assertTrue(scoring.run_one(self.work,worker))
        self.assertEqual(dispatch.remaining(self.work),2267)
        with self.assertRaisesRegex(Hold,"Outside restricted"):
            scoring.ResidualBatch(self.work,worker).claim()
        self.assertEqual(leases.stale_tokens(self.work),[])
        for grant in (dict(generic=1),dict(generic_budget=1),dict(epoch="lost"),
                      dict(supplementary=2),dict(pid=-1),dict(at=time.time()-16)):
            old=data(self.local/"grant.json")
            atomic(self.local/"grant.json",dict(old,**grant))
            with self.assertRaises(Hold):
                worker.validate()
            atomic(self.local/"grant.json",old)
        for invalid in (None,("new","permit"),("build","revoked")):
            with patch.object(leases,"_binding",return_value=invalid),self.assertRaises(Hold):
                worker.validate()
        atomic(self.root/"protected-only",{})
        with self.assertRaises(Hold):
            worker.validate()
        self.assertEqual(dispatch.remaining(self.work),2267)

    def test_residual_dispatch_real_queue_and_recovery_without_generic_runner(self):
        # The protected allocator is the sole admission owner. No generic runner
        # initialization, queue mutation or standalone scheduler is available.
        fake=self.work/"group"
        atomic(fake/"cgroup.procs",str(os.getpid()).encode())
        atomic(self.work/"group-file",str(fake).encode())
        other=self.work/"population"
        (self.work/"rl-hpo-local").mkdir()
        starts=[]
        gate=SimpleNamespace(generic_cgroup=self.work/"group-file",lock=nullcontext,
                             demand=lambda:0, workers=lambda:len(starts))
        mod=SimpleNamespace(Gate=lambda w:gate,Board=lambda:None,LOCAL=self.local,
                            pop=SimpleNamespace(LOCAL=other),atomic=atomic)

        class Protected:
            requested = 0
            def __init__(self):
                raise AssertionError("legacy generic constructor called")
            def resources(self):
                pass
            def allocate(self, upstream):
                row=dict(signal(time.time()),target=self.requested,pid=os.getpid(),
                         generic=len(self.active),generic_budget=21-self.requested)
                for folder in (mod.LOCAL,other):
                    mod.atomic(folder/"grant.json",row)
                return self.requested

        def start(*args):
            starts.append(args[-1])
            return self.child

        mod.Campaign=Protected
        with patch.dict(os.environ,OLYMPICS_CAPACITY_DIR="fixture"), \
                patch.object(dispatch,"visual_open",return_value=False), \
                patch.object(dispatch,"permitted",return_value=self.permit), \
                patch.object(dispatch,"launch",side_effect=start):
            ctl=dispatch.dispatcher(self.work,mod)
            self.addCleanup(ctl.lock.close)
            ctl.tick()
            self.assertEqual(len(starts),1)
            worker=leases.Lease(self.work,starts[0])
            self.assertTrue(scoring.run_one(self.work,worker))
            self.assertEqual(dispatch.remaining(self.work),2267)
            current=data(self.local/"grant.json")
            self.assertEqual(current,data(other/"grant.json"))
            self.assertEqual((current["generic"],current["generic_budget"],current["supplementary"]),(0,0,1))
            ctl.requested=21
            ctl.tick()
            self.assertEqual(len(ctl.active),1)
            with self.assertRaises(Hold):
                worker.validate()
            with patch.object(leases,"live",return_value=False):
                self.child.poll=lambda:75
                ctl.pool.reap(time.time())
            self.assertFalse(ctl.active)
            self.assertFalse((self.work/"rl-hpo-local/queue.json").exists())

    def test_dead_owner_and_stale_recovery(self):
        worker=self.grant()
        job=scoring.ResidualBatch(self.work,worker).claim()
        self.assertEqual(len(leases.stale_tokens(self.work)),1)
        worker_v2.recover_abandoned(self.work,worker)
        self.assertEqual(leases.stale_tokens(self.work),[job["token"]])
        with self.assertRaises(Hold):
            scoring.recover(self.work,worker,job["token"])
        owner=self.root/"owners"/(job["token"]+".json")
        doc=data(owner)
        doc.update(lease="f"*32)
        atomic(owner,doc)
        with self.assertRaises(Hold):
            scoring.recover(self.work,worker,job["token"])
        doc.update(worker=[os.getpid(),"recycled","old-boot"])
        atomic(owner,doc)
        worker_v2.recover_abandoned(self.work,worker)
        self.assertFalse(leases.stale_tokens(self.work))
        self.assertFalse(scoring.recover(self.work,worker,job["token"]))
        self.assertEqual(scoring.ResidualBatch(self.work,worker).claim()["id"],job["id"])

    def test_budget_and_storage_boundaries(self):
        now=self.now
        base=signal(now)
        for correction in range(22):
            for viz in range(min(8,21-correction)+1):
                for upstream in range(22-correction-viz):
                    free=21-viz-upstream-correction
                    info=dict(base,visual=viz,critic_requested=upstream,corrected=correction)
                    self.assertLessEqual(dispatch.target(info,free,2268,now,ready(now),now+1),free)
                    with self.assertRaises(Hold):
                        dispatch.grant_view(info,"test",free+1)
        for shared,linux in [(25*leases.GIB,SPACE),(SPACE,21*leases.GIB)]:
            with self.assertRaises(Hold):
                leases.bounds(base,ready(now),now,now+1,shared,linux)
        for status in (dict(ready(now),at=now-601),dict(ready(now),blocked=["work"]),
                       dict(ready(now),phase="running",slower={"all":1798603201})):
            with self.assertRaises(Hold):
                leases.bounds(base,status,now,now+1,SPACE,SPACE)
        with self.assertRaises(Hold):
            leases.bounds(base,ready(now),now,now,SPACE,SPACE)
        with self.assertRaises(Hold):
            self.pool.renew(6,self.permit,now,None,protected=16)

    def test_stale_identity_and_bad_owner(self):
        worker=self.grant()
        file=self.root/"leases.json"
        doc=data(file)
        for k,v in (("at",self.now-20),("owner",None),("leases",{}),("registration","unknown"),
                    ("approval","mismatch"),("epoch","old"),("mode","draining")):
            atomic(file,dict(doc,**{k:v}))
            with self.assertRaises(Hold):
                worker.validate()

    def test_repeated_failures_disable_optional_only(self):
        for _ in range(3):
            self.pool.children["x"]=(SimpleNamespace(poll=lambda:1),None,True)
            self.pool.reap(time.time())
        self.assertTrue((self.root/"protected-only").exists())
        self.pool.renew(21,self.permit,self.now+70,lambda _:self.fail("unwanted job"))
        self.assertFalse(self.pool.children)
        self.assertFalse((self.local/"hold").exists())

    def test_private_pilot_excludes_registered_keys_and_withdrawal(self):
        with self.assertRaisesRegex(Hold,"capacity required"):
            simulation_fixture.prove(self.work,permit=lambda:False,compatibility={})
        doc=data(self.root.parent/"supplement/registration.json")
        self.assertEqual(dispatch.cohort_remaining(self.work),84)
        keys={c["key"] for c in doc["panel"]}
        proto=self.local/dispatch.VERSION/"protocol.json"
        atomic(proto,dict(semantics="synthetic",confirmation={"x":[[12345]]}))
        mock=dict(registration=self.seal,permission=self.permit)
        with patch.object(simulation_fixture,"science",return_value=tuple(self.permit)):
            with self.assertRaisesRegex(Hold,"withdrawn"):
                simulation_fixture.prove(self.work,permit=iter([True,False]).__next__,compatibility=mock)
            plan=simulation_fixture.prove(self.work,permit=lambda:True,compatibility=mock)
            self.assertEqual(plan["checks"],120)
        fresh=simulation_fixture.rehearsal_cases(self.work,doc)
        self.assertFalse({c["key"] for c in fresh}&keys)
        atomic(proto,dict(confirmation={"x":[[fresh[0]["key"]]]}))
        with self.assertRaises(Hold):
            simulation_fixture.rehearsal_cases(self.work,doc)
        self.assertEqual(dispatch.remaining(self.work),2268)

    def test_no_unregistered_protocol_translation(self):
        active=dict(path=str(self.work),semantics="unknown",files={})
        atomic(self.work/"correction/compatibility.json",{})
        with self.assertRaises(Hold):
            scoring.simulator_binding(self.work,"legacy",active)

    def test_real_sealed_binding_if_present(self):
        w=Path(__file__).resolve().parents[3]
        if not (w/LOCAL/"r41/active.json").exists():
            self.skipTest("Private registration required")
        raw=data(w/LOCAL/"r41/active.json")
        doc=data(w/"rl-presentation-local/supplement/registration.json")
        self.assertTrue(scoring.simulator_binding(w,doc["semantics"],raw))
        with self.assertRaises(Hold):
            scoring.simulator_binding(w,"forged",raw)

    def test_counted_pilot_trial_and_full_progression(self):
        self._progression()

    def test_failed_pilot_cannot_authorize_after_cooldown(self):
        self._progression(fail_after_proposal=True)

    def _progression(self,fail_after_proposal=False,concurrent=False):
        """Real subprocess and SQLite boundaries, with a disposable deterministic physics fixture."""
        from . import qualification
        (self.root/"approved.json").unlink()
        (self.root/"first-trial.json").unlink()
        if concurrent:
            self.enterContext(patch.object(dispatch.handover,"delivery",
                return_value=dict(build="build",science="permit",matrix="m",delivery="d")))
        busy=6 if concurrent else 0
        atomic(self.root/"retired.json",dict(retired=True,mode=dispatch.residual.MODE if concurrent else None))
        atomic(self.root/"transferred",{"retired":sha(self.root/"retired.json")})
        atomic(self.local/dispatch.VERSION/"protocol.json",dict(semantics="synthetic",confirmation={"x":[[42]]}))
        fake=self.work/"group"
        atomic(fake/"cgroup.procs",str(os.getpid()).encode())
        atomic(self.work/"group-file",str(fake).encode())
        (self.work/"rl-hpo-local").mkdir()
        children=[]
        gate=SimpleNamespace(generic_cgroup=self.work/"group-file",lock=nullcontext,demand=lambda:0,
            workers=lambda:busy*int(bool(children) or hasattr(mod, "started"))+sum(p.is_alive() for p in children))
        other=self.work/"population"
        mod=SimpleNamespace(Gate=lambda w:gate,Board=lambda:None,LOCAL=self.local,
                            pop=SimpleNamespace(LOCAL=other),atomic=atomic)
        class Protected:
            def resources(self):
                pass
            def allocate(self,upstream):
                mod.started=True
                self.children={str(i):(None,None,dict(kind="measure")) for i in range(busy)}
                for folder in (mod.LOCAL,other):
                    mod.atomic(folder/"grant.json",dict(signal(time.time()),pid=os.getpid(),
                               generic=len(self.active),generic_budget=21-busy,corrected=busy,target=busy))
                return busy
        mod.Campaign=Protected
        def launch(w,m,g,key,script="worker_v2.py"):
            handler=qualification.perform if script=="qualification.py" else worker_v2.run
            def run():
                rc=handler(w,key)
                if fail_after_proposal and not children and rc==0:
                    os._exit(17)  # Proposal was fsynced but the child's final exit failed.
                raise SystemExit(rc)
            child=multiprocessing.get_context("fork").Process(target=run)
            child.start()
            children.append(child)
            return SimpleNamespace(pid=child.pid,poll=lambda:child.exitcode,terminate=child.terminate)
        def archive(workspace,root,retired,*,permit):
            self.assertTrue(permit())
            atomic(root/"archive-verified.json",{"test":True})
            return sha(root/"archive-verified.json")
        def join(i):
            children[i].join(12)
            self.assertEqual(children[i].exitcode,0)
        revision=self.work/"runner"
        atomic(revision/"run",b"fixture")
        atomic(self.local/"r41/active.json",dict(path=str(revision)))
        binding=dict(registration=self.seal,permission=self.permit,drivers={},launcher=sha(revision/"run"))
        with patch.dict(os.environ,OLYMPICS_CAPACITY_DIR="fixture"), \
                patch.object(dispatch,"closed",return_value=(10,False,False) if concurrent else (0,True,True)), \
                patch.object(dispatch,"visual_open",return_value=False), \
                patch.object(dispatch,"revisions",return_value={}), \
                patch.object(dispatch,"compatible",return_value=binding), \
                patch.object(dispatch,"science",return_value=self.permit), \
                patch.object(dispatch.handover,"release",return_value={"test":True}), \
                patch.object(simulation_fixture,"science",return_value=tuple(self.permit)), \
                patch.object(qualification,"inventory",side_effect=archive), \
                patch.object(qualification,"verified_tests",return_value="tests"), \
                patch.object(qualification.arena,"held",return_value=True), \
                patch.object(dispatch,"scoring_stop",return_value=time.time()+600), \
                patch.object(qualification,"scoring_stop",return_value=time.time()+600), \
                patch.object(dispatch,"launch",side_effect=launch) as spawn:
            atomic(self.work/"rl-distill-hpo-local/capacity/sd-finished",b"")
            ctl=dispatch.dispatcher(self.work,mod)
            self.addCleanup(ctl.lock.close)
            ctl.tick()
            self.assertEqual(len(children),1)
            self.assertEqual(data(self.local/"grant.json")["supplementary"],1)
            if fail_after_proposal:
                children[0].join(12)
                self.assertEqual(children[0].exitcode,17)
                key=ctl.verifier[1]
                folder=qualification.attempt(self.root,key)
                self.assertTrue((folder/"proposal.json").exists())
                # Even an old-style clearance cannot bootstrap the failed trial.
                atomic(self.root/"clearance.json",data(folder/"proposal.json"))
                ctl.tick()
                self.assertEqual(data(folder/"exit.json")["returncode"],17)
                self.assertFalse(qualification.successful(self.root))
                self.assertFalse(ctl.active)
                self.assertFalse((self.root/"approved.json").exists())
                self.assertEqual(dispatch.remaining(self.work),2268)
                atomic(self.root/"retry.json",dict(attempts=1,after=0))
                ctl.tick()
                self.assertEqual(len(children),2)
                self.assertEqual(spawn.call_args.kwargs["script"],"qualification.py")
                self.assertNotEqual(ctl.verifier[1],key)
                self.assertFalse((self.root/"approved.json").exists())
                join(1)
                for child in children:child.close()
                return
            join(0)
            self.assertFalse((self.root/"approved.json").exists())
            self.assertEqual(dispatch.remaining(self.work),2268)
            self.assertFalse(qualification.successful(self.root))
            self.assertFalse((self.root/"clearance.json").exists())
            ctl.tick()
            self.assertTrue(qualification.successful(self.root))
            self.assertEqual(data(self.root/"clearance.json")["pilot"]["checks"],120)
            self.assertEqual(len(children),2,data(self.root/"status.json"))
            self.assertEqual(ctl.pool.stage,"trial")
            join(1)
            ctl.tick()
            self.assertEqual(ctl.pool.stage,"drain")
            self.assertEqual(len(children),2)
            self.assertEqual(dispatch.remaining(self.work),2267)
            # Stop at full authorization. No need to simulate the remaining races.
            spawn.side_effect=lambda *a:self.child
            ctl.tick()
            self.assertEqual(ctl.pool.stage,"full",data(self.root/"status.json"))
            self.assertEqual(len(ctl.active),2)
            self.assertEqual(data(self.local/"grant.json")["corrected"],busy)
            self.assertEqual(data(self.local/"grant.json")["generic_budget"],0)
            for child in children:child.close()

    def test_archive_permit_revocation(self):
        from . import qualification as q
        worker=leases.identity(os.getpid())
        key="e"*32
        slot=dict(token=key,worker=worker,owner=worker,epoch=self.pool.epoch,at=self.now)
        atomic(self.root/"verifier.json",slot)
        base=dispatch.grant_view(dict(signal(self.now),pid=os.getpid()),self.pool.epoch,1)
        atomic(self.local/"grant.json",base)
        check=lambda:q.permit(self.work,self.root,key)
        self.enterContext(patch.object(q.arena,"held",return_value=True))
        self.enterContext(patch.object(q,"scoring_stop",return_value=self.now+60))
        self.assertTrue(check())
        for marker in (self.root/"protected-only",self.root/"terminal.json",self.local/"hold"):
            with self.subTest(marker=marker.name):
                marker.touch()
                with self.assertRaises(Hold):check()
                marker.unlink()
        for change in (dict(epoch="other"),dict(at=self.now-30),dict(supplementary=0),
                       dict(target=1),dict(visual=1),dict(usage=dict(base["usage"],memory=1)),
                       dict(usage=dict(base["usage"],temperature=95)),dict(usage=dict(base["usage"],local=1))):
            atomic(self.local/"grant.json",dict(base,**change))
            with self.subTest(change=change),self.assertRaises(Hold):check()
        atomic(self.local/"grant.json",base)
        with patch.object(leases.shutil,"disk_usage",return_value=SimpleNamespace(free=0)),self.assertRaises(Hold):
            check()
        with patch.object(q,"scoring_stop",return_value=self.now-1),self.assertRaises(Hold):
            check()
        self.assertTrue(check())

    def test_archive_stops_on_release_change(self):
        from . import qualification as q
        atomic(self.root/"retired.json",{"test":True})
        atomic(self.root/"transferred",b"ok")
        def audit(workspace,root,retired,*,permit):
            self.assertTrue(permit())
            permit()
            self.fail("should have denied the second check")
        with patch.object(q,"permit",return_value=True),patch.object(q,"verified_tests",return_value="tests"), \
                patch.object(q.handover,"release",side_effect=["ok","ok","changed"]), \
                patch.object(q.dispatch,"closed",return_value=(0,True,True)), \
                patch.object(q,"inventory",side_effect=audit),self.assertRaisesRegex(Hold,"authorization changed"):
            q.perform(self.work,"b"*32)
        self.assertFalse((self.root/"archive-verified.json").exists())
