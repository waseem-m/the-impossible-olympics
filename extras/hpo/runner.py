"""Local deadline scheduler. Holds one lock, stores atomic receipts, and needs no chat."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
import traceback
from time import sleep, time

from archive_store import artifacts, workspace
from hpo import design, queue
from refinement.evaluation import records
from tier1.common import read, save, sha, stamp, versions

EXTRAS=Path(__file__).resolve().parents[1]
DEV_EST=.19                        # worker-seconds per start across a representative case suite
RATE=dict(switch=850,wide=900,running=1200,hurdle=1250)
NOMINATE=design.PACKAGE-16*3600
PACK_RESERVE=4*3600
FINAL_RESERVE=2*3600
SOURCE_FAMILY={"physics":("switch","running"),"hurdles":("wide","hurdle")}


class Campaign:
    def __init__(self, root, local, workers):
        self.root,self.local,self.workers=root,local,workers
        self.root.mkdir(parents=True,exist_ok=True)
        self.local.mkdir(parents=True,exist_ok=True)
        self.lock=(local/"runner.lock").open("w")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registration=root/"registration.json"
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if not registration.is_file():
            save(registration,dict(commit=revision,versions=versions(),created=stamp(),
                preflight=read(local/"preflight.json"),bounds=design.RANGES,panels=design.PANEL,
                methods=design.METHODS,parents=records(design.FROZEN),initial=design.initial_blocks(),
                probes=list(design.mechanism_blocks()),windows=design.HORIZONS,baselines={f:design.recipe(f) for f in design.BASE},
                sobol={f:list(design.sobol(f,48)) for f in design.BASE},package=design.PACKAGE,
                cutoff=design.CUTOFF,floors=design.FLOORS,share="one quarter of training slots for first-time settings"))
        self.reg=read(registration)
        assert self.reg["versions"] == versions(), "Use the registered environment"
        amendment = None
        if self.reg["commit"] != revision:
            amendment = read(root/"wide-recovery.json")
            assert amendment["registration_sha"] == sha(registration)
            if amendment["revision"] != revision:
                repair = read(root/"report-recovery.json")
                assert repair["registration_sha"] == sha(registration)
                assert repair["previous_revision"] == amendment["revision"]
                if repair["revision"] != revision:
                    deadline = read(root/"deadline-extension.json")
                    assert deadline["registration_sha"] == sha(registration)
                    assert deadline["previous_revision"] == repair["revision"]
                    assert deadline["cutoff"] == design.CUTOFF
                    if deadline["revision"] != revision:
                        storage = read(root/"storage-reserve.json")
                        assert storage["registration_sha"] == sha(registration)
                        assert storage["previous_revision"] == deadline["revision"]
                        assert storage["revision"] == revision, "Use a verified campaign revision"
                        assert tuple(storage["floors"]) == design.FLOORS
        self.parents=self.reg["parents"]
        self.path=root/"queue.json"
        default=dict(blocks=design.initial_blocks()+self.reg["probes"],admitted=[],failed={},nominations={},
                     last_followup=None,packages=[],seals={},stress_scheduled=[])
        self.state=read(self.path) if self.path.exists() else default
        self.blocks=self.state["blocks"]
        self.active={}
        self.progress_cache={}
        self.pause=local/"pause-workers"
        self.failed=self.state["failed"]
        self.started=time()
        self.report_retry = {}
        if amendment is not None and self.state.get("wide_recovery") != amendment["revision"]:
            for task, attempts in amendment["failed_attempts"].items():
                assert task.startswith("fit-wide-whole-") and attempts == 2
                assert self.failed[task] == attempts
                del self.failed[task]
            self.state["wide_recovery"] = amendment["revision"]
            self.persist()

    def persist(self):
        save(self.path,self.state,replace=True)

    def jobdir(self, b, method, cfg, seed, ident):
        path=self.root/"runs"/ident
        parent=self.parents["Switch"] if b["family"]=="switch" else (
               self.parents["horizon/wide/1536"] if b["family"]=="wide" else None)
        d=dict(family=b["family"],method=method,cfg=cfg,seed=seed,parent=parent)
        if not (path/"job.json").is_file():
            save(path/"job.json",d)
        else:
            assert read(path/"job.json")==d
        return path

    def dead(self, key):
        return self.failed.get(key,0)>=2

    def launch(self, key, module, args, block=None, explore=None):
        log=(self.local/(key+".log")).open("ab")
        try:
            p=subprocess.Popen([sys.executable,"-m",module,*map(str,args)],cwd=EXTRAS,
                 stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
        finally:
            log.close()
        self.active[key]=(p,block,explore,time())

    def collect(self):
        for k,(p,b,e,started) in list(self.active.items()):
            code=p.poll()
            if code is None:
                continue
            if code:
                self.failed[k]=self.failed.get(k,0)+1
            with (self.local/"worker-time.jsonl").open("a") as log:
                log.write(json.dumps(dict(task=k,block=b,seconds=time()-started,exit=code,at=stamp()))+"\n")
            del self.active[k]
        self.persist()

    def progress(self, ident):
        if ident not in self.progress_cache:
            path=self.root/"runs"/ident/"progress.json"
            self.progress_cache[ident]=read(path) if path.is_file() else {}
        return self.progress_cache[ident]

    def resources(self):
        local,shared=disk_usage(self.local).free,disk_usage(self.root).free
        largest=max((x.get("packet_bytes",0) for x in self.progress_cache.values()),default=0)
        # Two rolling recovery slots, a retained milestone, and a temporary write.
        projected=self.workers*max(128*1024**2,4*largest)
        mem=None
        for row in Path("/proc/meminfo").read_text().splitlines():
            if row.startswith("MemAvailable:"):
                mem=int(row.split()[1])*1024
        therm=[]
        for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                therm.append(int(p.read_text())/1000.)
            except (OSError, ValueError):
                pass
        temp=max(therm,default=0.)
        ok=(local>=design.FLOORS[0]+128*1024**2 and shared>=design.FLOORS[1]+projected
            and (mem is None or mem>=8*design.GIB) and temp<91.)
        if not ok:
            self.pause.touch()
        elif self.pause.exists():
            self.pause.unlink()
        return ok,dict(local=local,shared=shared,projected=projected,memory=mem,temperature=temp,storage_floors=design.FLOORS)

    def remaining(self, b, end):
        # Compute seconds of work across whole runs, then account for waves/slot sharing.
        work=0.
        available=[]
        for method,label,cfg,seed,i in design.lanes(b):
            p=self.progress(i)
            if p.get("seconds",0)>15 and p["increment"]:
                available.append(p["increment"]/p["seconds"])
        from statistics import median
        rate=median(available) if available else self.reg["preflight"].get("rates",{}).get(b["family"],RATE[b["family"]])
        tasks=design.lanes(b)
        for method,label,cfg,seed,i in tasks:
            moved=self.progress(i).get("age",0)
            # Longer/more numerous PPO update passes can dominate simulator cost.
            base=design.recipe(b["family"])
            scale=.45+.55*(cfg["epochs"]/base["epochs"])*(base["batch"]/cfg["batch"])
            work+=max(0,end-moved)/rate*max(.8,scale)
            if not (self.root/"runs"/i/f"dev-{end}.json").is_file():
                work+=len(self.reg["panels"]["dev"])*DEV_EST
        return work*1.2

    def admits(self, b, now):
        horizon=(design.PACKAGE-PACK_RESERVE if now<design.PACKAGE else design.CUTOFF-FINAL_RESERVE)
        pending=[x for x in self.blocks if x["id"] in self.state["admitted"]
                 and not self.block_done(x) and x["id"]!=b["id"]]
        committed=sum(self.remaining(x,x["end"]) for x in pending)
        needed=self.remaining(b,b["end"])
        # Don't consume the entire remaining window on one new block.
        worker_limit=max(1,self.workers-1)
        wave=max(1,min(worker_limit,len(design.lanes(b))))
        return max((committed+needed)/worker_limit,needed/wave) <= horizon-now

    def run_failed(self, ident):
        return any(k.startswith(f"fit-{ident}-") and count>=2 for k,count in self.failed.items())

    def block_done(self,b):
        end=b["end"]
        return all((self.root/"runs"/i/f"dev-{end}.json").is_file() or self.run_failed(i)
                   or self.dead(f"eval-{i}-dev-{end}")
                   for m,l,c,s,i in design.lanes(b))

    def policy(self, path, age):
        p=path/f"policy-{age}.pt"
        side=p.with_suffix(".json")
        if side.is_file() and p.is_file():
            return str(p),read(side)["sha"]
        return None

    def make_request(self, path, age, family, cfg, parent=None):
        if age is None:
            file,token=None,parent["checksum"]
        else:
            policy=self.policy(path,age)
            if policy is None:
                return None
            file,token=policy
        return dict(family=family,cfg=cfg,parent=parent,weights=file,sha=token)

    def eval_dispatch(self, key, req, destination, split, seal=None):
        if destination.is_file() or self.dead(key) or key in self.active:
            return False
        source=self.root/"requests"/(key+".json")
        meta=dict(req,split=split)
        if seal:
            meta["seal"]=str(seal)
        if source.is_file():
            assert read(source)==meta
        else:
            save(source,meta)
        self.launch(key,"hpo.score",(source,destination))
        return True

    def validation(self, now):
        # Only development files feed nomination. One nominee per track per publication window.
        scored=[]
        admitted=set(self.state["admitted"])
        for b in self.blocks:
            if b["id"] not in admitted or b.get("focus")=="confirm":
                continue
            for age in design.milestones(b["family"],b["end"]):
                rows=queue.contrasts(self.root,b,age)
                if rows is None:
                    continue
                for r in rows:
                    if r["passes"]:
                        r=dict(r, family=b["family"])
                        scored.append((queue.utility(r),age,b["id"],r))
        for track in ("physics","hurdles"):
            window="main" if now<design.PACKAGE else "supplement"
            name=f"{track}-{window}"
            choices=[x for x in scored if queue.track(x[3]["family"])==track]
            if name not in self.state["nominations"] and choices:
                full=[b for b in self.blocks if b["family"] in SOURCE_FAMILY[track] and b["id"] in admitted
                      and self.block_done(b) and b.get("focus")!="confirm"]
                warm_and_fresh=len({b["family"] for b in full})>=2
                if warm_and_fresh or now>=NOMINATE:
                    _,age,bid,hit=max(choices,key=lambda x:(x[3]["score"],x[0],-x[1],x[2],x[3]["run"]))
                    if any(n["run"]==hit["run"] for n in self.state["nominations"].values()):
                        preferred=[x for x in choices if all(n["run"]!=x[3]["run"] for n in self.state["nominations"].values())]
                        if not preferred:
                            continue
                        _,age,bid,hit=max(preferred,key=lambda x:(x[3]["score"],x[0],-x[1],x[2],x[3]["run"]))
                    b=next(b for b in self.blocks if b["id"]==bid)
                    marks=[]
                    for a in design.milestones(b["family"],b["end"]):
                        if queue.evidence(self.root,b,a) is not None:
                            marks.append(a)
                    self.state["nominations"][name]=dict(**hit,ages=marks,block=bid)
        self.persist()

    def nomination_jobs(self, allow_stress):
        for name,n in self.state["nominations"].items():
            d=self.root/"athletes"/name
            path=self.root/"runs"/n["run"]
            job=read(path/"job.json")
            basis=next(b for b in self.blocks if b["id"]==n["block"])
            base_id=design.run_id(basis["family"],n["method"],basis["recipes"]["base"],n["seed"])
            base_path=self.root/"runs"/base_id
            seal=d/"seal.json"
            if not seal.is_file():
                for age in n["ages"]:
                    for label,p in (("candidate",path),("default",base_path)):
                        meta=read(p/"job.json")
                        req=self.make_request(p,age,n["family"],meta["cfg"],meta["parent"])
                        dest=d/f"validation-{label}-{age}.json"
                        if req and not dest.is_file():
                            yield f"{name}-val-{label}-{age}",req,dest,"validation",None
                ages=[a for a in n["ages"] if all((d/f"validation-{role}-{a}.json").is_file()
                                                 for role in ("candidate","default"))]
                if len(ages)!=len(n["ages"]) or not ages:
                    continue
                def value(a):
                    x,y=[read(d/f"validation-{role}-{a}.json")["rows"] for role in ("candidate","default")]
                    r=queue.comparison(n["family"],x,y)
                    return (r["safe"],max(r["gain"]/(.05 if queue.track(n["family"])=="physics" else .04),
                                          r["speed"]/.03),-a)
                age=max(ages,key=value)
                participants=[self.make_request(p,age,n["family"],read(p/"job.json")["cfg"],job["parent"])
                              for p in (path,base_path)]
                fixed=("Switch","Flux") if queue.track(n["family"])=="physics" else ("horizon/wide/1536","Spring")
                participants.extend(self.make_request(None,None,n["family"],None,self.parents[k]) for k in fixed)
                assert all(participants)
                save(seal,dict(age=age,participants=participants,labels=["candidate","default",*fixed]))
            for i,req in enumerate(read(seal)["participants"]):
                for split in ("independent","stress") if allow_stress else ("independent",):
                    yield f"{name}-{split}-{i}",req,d/f"{split}-{i}.json",split,seal

    def recipe_jobs(self):
        for b in self.blocks:
            if b.get("focus")!="confirm" or not self.block_done(b) or queue.evidence(self.root,b) is None:
                continue
            dest=self.root/"confirmed"/b["id"]
            seal=dest/"seal.json"
            if not seal.is_file():
                infos=[]
                for method,label,cfg,seed,i in design.lanes(b):
                    p=self.root/"runs"/i
                    infos.append(self.make_request(p,b["end"],b["family"],cfg,read(p/"job.json")["parent"]))
                save(seal,dict(participants=infos,runs=[i for _,_,_,_,i in design.lanes(b)]))
            for req,i in zip(read(seal)["participants"],read(seal)["runs"]):
                yield f"confirm-{i}-{b['end']}",req,self.root/"runs"/i/f"independent-{b['end']}.json","independent",seal

    def scores(self, now):
        # Finish low-cost common curves; those receipts allow selection to proceed.
        for b in self.blocks:
            if b["id"] not in self.state["admitted"]:
                continue
            for age in design.milestones(b["family"],b["end"]):
                for method,label,cfg,seed,i in design.lanes(b):
                    p=self.root/"runs"/i
                    if self.policy(p,age):
                        req=self.make_request(p,age,b["family"],cfg,read(p/"job.json")["parent"])
                        yield f"eval-{i}-dev-{age}",req,p/f"dev-{age}.json","dev",None
        yield from self.nomination_jobs(now<design.CUTOFF-FINAL_RESERVE and
                                       not design.PACKAGE-PACK_RESERVE<=now<design.PACKAGE)
        yield from self.recipe_jobs()

    def waiting(self, b):
        # Equal opportunity within every rung. For an unadmitted block, estimates
        # can still credit immutable completed endpoints from a previous block.
        end=next((age for age in design.milestones(b["family"],b["end"])
                  if any(not self.policy(self.root/"runs"/i,age) and not self.run_failed(i)
                         for _,_,_,_,i in design.lanes(b))),None)
        if end is None:
            return []
        return [(method,cfg,seed,i,end) for method,label,cfg,seed,i in design.lanes(b)
                if not self.policy(self.root/"runs"/i,end) and not self.run_failed(i)
                and not any(k.startswith(f"fit-{i}-") for k in self.active)]

    def training(self, now):
        if design.PACKAGE-PACK_RESERVE<=now<design.PACKAGE or now>=design.CUTOFF-FINAL_RESERVE:
            return
        queue.register_followups(self.root,self.blocks,set(self.state["admitted"]))
        active=list(self.state["admitted"])
        done={b["id"] for b in self.blocks if b["id"] in active and self.block_done(b)}
        live_blocks=[b for b in self.blocks if b["id"] in active and b["id"] not in done]
        pending_sobol={b["family"] for b in self.blocks if b.get("focus")=="sobol" and b["id"] not in done}
        self.blocks.extend(b for b in queue.next_sobol(self.blocks,self.reg["sobol"]) if b["family"] not in pending_sobol)
        candidates=[]
        for b in self.blocks:
            if b["id"] in done:
                continue
            if b["id"] not in active and b.get("focus") in ("ratio","critic","saturation","grad") and not queue.diagnostic(self.root,b):
                continue
            jobs=self.waiting(b)
            if jobs:
                candidates.append((b,jobs))
        ntrain=sum(e is not None for p,b,e,t in self.active.values())
        nexplore=sum(e is True for p,b,e,t in self.active.values())
        # Core warm blocks initialize first. One quarter of subsequent slots is
        # offered to new configurations even while confirmations are pending.
        reserve=nexplore<max(1,self.workers//4) and all(k in active for k in ("switch-warm","wide-warm"))
        def ordering(item):
            b,_=item
            unmatched=sum(queue.track(x["family"])==queue.track(b["family"]) for x in live_blocks)
            priority=queue.rank(b,set(active),done,self.state["last_followup"])[0]
            initial=0 if b["id"] in ("switch-warm","wide-warm") and b["id"] not in active else 1
            return (initial,(0 if b["exploration"] else 1) if reserve else 0,priority,unmatched,b["id"])
        for b,jobs in sorted(candidates,key=ordering):
            # Use an idle training slot for a ready score if one is already pending.
            if ntrain>=self.workers:
                return
            if b["id"] not in active:
                if not self.admits(b,now):
                    continue
                self.state["admitted"].append(b["id"])
                if b.get("focus")=="confirm":
                    self.state["last_followup"]="confirm"
                elif b["extension"]:
                    self.state["last_followup"]="extension"
            method,cfg,seed,i,age=jobs[0]
            path=self.jobdir(b,method,cfg,seed,i)
            cutoff=design.PACKAGE-PACK_RESERVE if now<design.PACKAGE else design.CUTOFF-FINAL_RESERVE
            self.persist()
            self.launch(f"fit-{i}-{age}","hpo.fit",(path,age,cutoff,self.pause),b["id"],b["exploration"])
            return

    def report(self, mode, usage):
        now = time()
        if now < self.report_retry.get(mode, 0):
            return False
        try:
            from hpo.report import publish
            publish(self, mode, usage)
        except Exception:
            self.report_retry[mode] = now + 300
            print(f"{stamp()} {mode} report failed", file=sys.stderr, flush=True)
            traceback.print_exc()
            return False
        self.report_retry.pop(mode, None)
        return True

    def loop(self):
        while True:
            self.progress_cache.clear()
            self.collect()
            now=time()
            for path in (self.root/"runs").glob("*"):
                self.progress(path.name)
            ok,usage=self.resources()
            if now>=design.CUTOFF:
                self.pause.touch()
                self.collect()
                for process,_,_,_ in self.active.values():
                    process.terminate()
                self.report("final",usage)
                return
            if now>=design.PACKAGE and "main" not in self.state["packages"]:
                if self.report("main",usage):
                    self.state["packages"].append("main")
            self.validation(now)
            if ok:
                while len(self.active)<self.workers:
                    launched=False
                    for job in self.scores(now):
                        if self.eval_dispatch(*job):
                            launched=True
                            break
                    if not launched:
                        count=len(self.active)
                        self.training(now)
                        if len(self.active)==count:
                            break
            self.persist()
            self.report("status",usage)
            sleep(12 if self.active else 45)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--local",type=Path,required=True)
    p.add_argument("--namespace",default="deadline-ppo-hpo-v1")
    a=p.parse_args()
    Campaign(artifacts(a.namespace),a.local,a.workers).loop()


if __name__=="__main__":
    main()
