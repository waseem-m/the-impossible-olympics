"""Post-panel admission under the ONE existing allocator. No generic entry or Arena hold."""
from contextlib import closing
import os
import time

from . import arena, endpoint as ep, endpoint_ledger as ledger, freeze, handover, leases
from .safety import LOCAL, atomic, data, digest, encode, readonly, require, sha


def idle(workspace):
    # Never acquire a shared lock that could block a dashboard writer. The
    # dashboard uses LOCK_EX|LOCK_NB. Detect its lock via /proc instead.
    page=leases.directory(workspace).parent/"refresh.lock"
    if page.exists():
        info=page.stat()
        expected=(os.major(info.st_dev),os.minor(info.st_dev),info.st_ino)
        with open("/proc/locks") as records:
            for line in records:
                row=line.split()
                if len(row)>5 and row[1]=="FLOCK":
                    major,minor,inode=row[5].split(":")
                    require((int(major,16),int(minor,16),int(inode))!=expected,"Dashboard refreshing")
    with closing(readonly(workspace/"rl-population-local/board.sqlite")) as db:
        busy=db.execute("""SELECT 1 FROM jobs WHERE status IN ('pending','busy')
                            AND EXISTS (SELECT 1 FROM refs WHERE job=jobs.id) LIMIT 1""").fetchone()
    require(not busy,"Arena requests have priority")


def task(root,spec):
    """Reconstruct phase from immutable proofs and committed, contiguous reports."""
    auth=root/"authorization"
    s=ledger.state(root,spec)
    require(not s["failed"],"Unresolved diagnostic failures")
    if not (auth/"review.json").exists():
        require(not (auth/"trial.json").exists() and not s["done"] and not s["active"],
                "Missing panel review")
        return "review",1,s
    if not (auth/"trial.json").exists():
        require(s["done"]<=1 and s["active"]<=1 and (not s["done"] or s["trial_done"]),
                "Work before first batch verification")
        return "trial",1,s
    require(s["trial_done"],"Lost diagnostic trial")
    if s["group"]:
        last=root/"reports"/str(s["group"])/"verified.json"
        require(sha(last)==s["last_report"],"Changed report")
    if s["complete"]:
        return "complete",0,s
    if s["report"]:
        return f"report-{s['group']}",1,s
    return f"score-{s['group']}",min(ep.LIMIT,s["pending"]+s["active"]),s


def scope(root,stage):
    doc=dict(stage=stage,entry=sha(root.parent/"execution-v2"/ep.ENTRY),
             authority=sha(root/"authorization"/"basis.json"))
    if stage!="review":
        doc["review"]=sha(root/"authorization"/"review.json")
    if stage not in ("review","trial"):
        doc["trial"]=sha(root/"authorization"/"trial.json")
    return doc


def issue(root,name,record):
    p=root/"authorization"/(name+".json")
    ledger._publish(p, encode(record))
    return sha(p)


def _verified_exit(root,stage,base):
    cert=data(root/"authorization"/(stage+".json"))
    child={k:v for k,v in cert.items() if k not in ("owner","exit")}
    require(cert["stage"]==stage and type(cert["exit"]) is int and cert["exit"]==0
            and cert["basis"]==digest(base) and cert["scope"]==digest(scope(root,stage))
            and cert["worker"] and not leases.live(cert["worker"])
            and leases.TOKEN.fullmatch(cert["token"]) and leases.TOKEN.fullmatch(cert["epoch"])
            and sha(root/"authorization"/(cert["token"]+".json"))==digest(child),
            "Unverified diagnostic exit")
    return cert


def authorize(workspace,stage,base):
    root=ep.directory(workspace)
    auth=root/"authorization"
    require(data(auth/"basis.json")==base,"Changed admission evidence")
    if stage!="review":
        review=_verified_exit(root,"review",base)
        require(review["result"]["cohorts"]==12
                and review["result"]["smoke_races"]==3,"Lost panel review or simulator parity")
        if stage!="trial":
            trial=_verified_exit(root,"trial",base)
            require(trial["result"]["review"]==digest(review),"Lost restricted authorization")
            from .endpoint_data import validate
            spec=data(root/"registration.json")
            require(trial["result"]["packet"]==ledger.verify_trial(root,spec,validate,
                    lambda:ledger.check_lease(ep.veto,workspace,time.time())),"First diagnostic receipt changed")


class DiagnosticLease:
    """A separate capability. Never valid for the original panel or official board."""
    def __init__(self,workspace,token):
        self.workspace,self.token=workspace,token
        self.root=ep.directory(workspace)
        self.who=leases.identity(os.getpid())
        self.last=0.
        require(leases.TOKEN.fullmatch(token) and self.who,"Missing diagnostic process")
        state=data(self.root/"leases.json")
        self.epoch=state["epoch"]
        self.stage=state["stage"]
        self.trial=self.stage=="trial"
        self.scope=state["scope"]
        self.authority=data(self.root/"authorization/basis.json")
        self.validate()

    def validate(self):
        return ledger.check_lease(self._validate)

    def _validate(self):
        root=self.root
        now=time.time()
        ep.veto(self.workspace,now)
        state=data(root/"leases.json")
        job=state["leases"].get(self.token)
        require(job and job["active"] and job["worker"]==self.who and leases.live(self.who)
                and state["version"]==leases.VERSION and state["mode"]=="presentation"
                and 0<=now-state["at"]<leases.TTL and leases.live(state["owner"])
                and state["epoch"]==self.epoch and state["stage"]==self.stage
                and len(state["leases"])<=(ep.LIMIT if self.stage.startswith("score-") else 1)
                and self.scope==state["scope"]==digest(scope(root,self.stage))
                and self.authority["registration"]==state["registration"]
                and self.authority["permission"]==state["permission"],"Diagnostic lease expired or changed")
        leases.production_check(self.workspace,state,now)
        grant=data(self.workspace/LOCAL/"grant.json")
        require(not any(grant[k] for k in ("critic_requested","count","visual","target","corrected")),
                "Higher-priority demand")
        control=leases.directory(self.workspace)
        require(self.authority["drain"]==sha(control/ep.PANEL)
                and self.authority["restoration"]==ep.restored(self.workspace,data(control/ep.PANEL))
                and handover.release(self.workspace)==data(control/ep.PANEL)["release"],
                "Withdrawal or changed delivery")
        idle(self.workspace)
        if time.monotonic()-self.last>=2 or not self.last:
            require(ep.basis(self.workspace)==self.authority,"Release changed")
            self.last=time.monotonic()
            (root/"beats"/self.token).touch()
        return True

    def released(self,token,who):
        self.validate()
        return bool(leases.TOKEN.fullmatch(token) and who and not leases.live(who)
                    and token not in data(self.root/"leases.json")["leases"])


class Pool(leases.Pool):
    post_panel=True

    def __init__(self,workspace):
        super().__init__(workspace,None,None)
        self.root=ep.directory(workspace)
        self.stage="waiting"
        self.last_done=None
        self.forecast=None
        self.sample=None

    def scope_digest(self):
        return digest(scope(self.root,self.stage))

    def collect(self):
        # Reaping is separate from granting. A crash before recording the exit
        # causes fresh readback, never inferred success or a repeat of a committed race.
        candidates=[]
        for token,(proc,who,_) in list(self.children.items()):
            rc=proc.poll()
            if (type(rc) is int and rc==0 and who and proc.pid==who[0] and not leases.live(who)
                    and self.stage in ("review","trial")):
                candidates.append((token,who))
        self.reap(time.time())
        for token,who in candidates:
            receipt=self.root/"authorization"/(token+".json")
            if token in self.children or not receipt.is_file():
                continue
            basis=ep.basis(self.workspace)
            proposed=data(receipt)
            require(data(self.root/"authorization/basis.json")==basis and proposed["basis"]==digest(basis)
                    and proposed["worker"]==who and proposed["token"]==token and proposed["epoch"]==self.epoch
                    and proposed["scope"]==self.scope==self.scope_digest()
                    and proposed["stage"]==self.stage,"Stale child verification")
            if self.stage=="trial":
                from .endpoint_data import validate
                spec=ep.spec_for(self.workspace)
                s=ledger.state(self.root,spec)
                require(s["done"]==1 and not s["active"] and not leases.live(s["trial_worker"])
                        and proposed["result"]["packet"]==ledger.verify_trial(self.root,spec,validate,
                            lambda:ep.veto(self.workspace,time.time())),"Trial readback failed")
            ep.veto(self.workspace,time.time())
            issue(self.root,self.stage,dict(proposed,exit=0,owner=self.owner))

    def plan(self):
        base=leases.directory(self.workspace)
        # Never re-enter panel qualification on recovery from a durable drain.
        if not (base/ep.ENTRY).is_file():
            return None,0,"No enrolled diagnostic"
        ep.veto(self.workspace,time.time())
        require((base/"arena-restored.json").is_file(),"Waiting for Arena restoration")
        idle(self.workspace)
        basis=ep.basis(self.workspace)
        spec=ep.spec_for(self.workspace)
        stage,n,s=task(self.root,spec)
        self.last_done=s["done"]
        if self.children and stage!=self.stage:
            return None,0,"Draining "+self.stage
        if not self.children and self.stage!=stage:
            self.stage=stage
            self.scope=None
        if stage=="complete":
            return None,0,"All four groups verified"
        if stage=="review":
            page=data(base.parent/"status.json")
            require(page["at"]>=data(base/ep.PANEL)["at"] and page["blocks"].get("supplementary")==12,
                    "Waiting for verified full-panel dashboard")
            issue(self.root,"basis",basis)
        authorize(self.workspace,stage,basis)
        self.registration=basis["registration"]
        self.approval=sha(base/"approved.json")
        if self.children:
            require(self.scope==self.scope_digest(),"Changed worker scope")
        return basis["permission"],n,stage

    def status(self,now,reason,slots):
        if self.last_done is not None and self.last_done<528 and slots and self.stage.startswith("score-"):
            if not self.sample or slots!=self.sample[2]:
                self.sample=(now,self.last_done,slots)
            start,before,_=self.sample
            if now-start>=45 and self.last_done>before:
                self.forecast=now+(528-self.last_done)*(now-start)/(self.last_done-before)
        else:
            self.sample=self.forecast=None
        atomic(self.root/"status.json",dict(at=now,stage=self.stage,reason=reason,done=self.last_done,
               total=528,active=len(self.children),slots=slots,registration=self.registration,
               eta_scoring=self.forecast,deadline=min(arena.RETURN_BY,freeze.scoring_stop(self.root.parent))))
