"""One owned process per live job. A stuck job never tears down sibling careers."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import multiprocessing as mp
import os
from pathlib import Path
from shutil import disk_usage
import time
import traceback

from critic_study import core
from finish_line import pool
from finish_line.lease import Lease, LIMIT
from fixed_race.study import token
from hpo.design import TZ
from tier1.common import read, save, sha, stamp
from .design import LOCAL, NEW, GRID, END, depth

GIB=1<<30


class Gate(Lease):
    def __init__(self,root=None):
        super().__init__(root)
        self.lease=self.root/'matrix-owner.json'

    def available(self,wanted):
        """Publish demand atomically. Grant only slots already yielded by generic HPO."""
        assert 0<=wanted<=LIMIT
        with self.lock():
            if self.finished.exists() or json.loads(self.request.read_text())[:2]!=list(self.owner):
                raise RuntimeError('Matrix lease lost')
            self.publish(self.request,[*self.owner,wanted])
            generic=self.workers()
            slots=min(wanted,max(0,LIMIT-generic))
            self.publish(self.root/'matrix-grant.json',dict(at=time.time(),requested=wanted,
                         granted=slots,generic=generic))
            return slots


def demand(active,ready,shared,ok):
    # The generic scheduler already budgets at least 128 MiB per slot for its own files.
    # Protect another 1.5 GiB of projected matrix outputs above the 20 GiB floor.
    if shared < (20+1.5+LIMIT/8)*GIB:
        return LIMIT
    return min(LIMIT,active+(ready if ok else 0))


def checkpoint(path,after,end):
    """Publish progress only when the atomic progress record and saved bytes agree."""
    try:
        info=read(path/'progress.json')
        a=info['age']
        if not after<a<=end or a%4096:
            return None
        for f in [path/f'state-{a}.json',path/'state-rolling-0.json',path/'state-rolling-1.json']:
            if not f.exists():
                continue
            row=read(f)
            if row['age']==a and sha(f.with_suffix('.pt'))==row['sha']:
                return info
    except (OSError,KeyError,TypeError,ValueError):
        pass  # retry on next scan, never reset on partial/corrupt data
    return None


@dataclass
class Watch:
    age:int
    last:float
    level:int=0

    def check(self,now,path,end,paused=False):
        if paused:
            self.last=now
            return 0
        progress=checkpoint(path,self.age,end)
        if progress:
            self.age=progress['age']
            self.level=0
            self.last=now
        level=sum(now-self.last>=s for s in (300,600,900))
        if level>self.level:
            self.level=level
            return level
        return 0


@dataclass
class Task:
    marker:Path
    fn:object
    args:tuple
    kind:str='evaluation'
    age:int=0

    @property
    def path(self):
        return self.marker.parent


def child(job,error):
    os.environ.pop('NOTIFY_SOCKET',None)
    try:
        job.fn(*job.args)
    except Exception:
        if job.age and (job.path/'pause').exists():
            return
        save(error,dict(at=stamp(),trace=traceback.format_exc()),replace=True)
        raise


def stop(proc):
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
    if proc.is_alive():
        proc.kill()
    proc.join()


class Batch:
    def __init__(self,out,gate,name,local=LOCAL,limit=LIMIT):
        self.out,self.gate,self.name,self.local,self.limit=out,gate,name,local,limit
        self.active={}
        self.jobs={}
        self.failed=set()
        self.done=set()
        self.start=time.monotonic()
        self.next_report=0
        self.rates={}

    def key(self,j):
        return token(str(j.marker))

    def errors(self,j):
        return self.out/'errors'/self.key(j)

    def add(self,j):
        if j.marker in self.jobs:
            return
        self.jobs[j.marker]=j
        if j.marker.exists():
            self.done.add(j.marker)
        elif (self.errors(j)/'3.json').exists():
            self.failed.add(j.marker)

    def launch(self,j):
        now=time.monotonic()
        start=0
        if j.age:
            j.path.mkdir(parents=True,exist_ok=True)
            (j.path/'pause').unlink(missing_ok=True)
            from hpo.fit import latest
            start=latest(j.path)[0]
        error=self.errors(j)/'latest.json'
        error.unlink(missing_ok=True)
        proc=mp.get_context('fork').Process(target=child,args=(j,error))
        proc.start()
        self.active[j.marker]=(proc,Watch(start,now),now,start)

    def collect(self,ok):
        for marker,(proc,watch,began,origin) in list(self.active.items()):
            now=time.monotonic()
            j=self.jobs[marker]
            reason=''
            paused=False
            if j.age:
                flag=j.path/'pause'
                if not ok and proc.is_alive() and not flag.exists():
                    flag.touch(exist_ok=True)
                paused=flag.exists()
                if paused and ok and proc.is_alive():
                    # A completed resource pause exits normally. Once resources return, a
                    # process stuck before its next rollout is subject to the watchdog again.
                    flag.unlink(missing_ok=True)
                    paused=False
                level=watch.check(now,j.path,j.age,paused)
                if watch.age>origin and watch.last>began:
                    self.rates[j.path]=(watch.age-origin)/(watch.last-began)
                if level:
                    from hpo.fit import latest
                    row=dict(at=stamp(),marker=str(marker),pid=proc.pid,alive=proc.is_alive(),
                             age=watch.age,seconds=now-watch.last,level=level,resources_ok=ok,
                             latest_valid=latest(j.path)[0],shared_free=disk_usage(self.out).free)
                    print('Progress warning',row,flush=True)
                    save(self.errors(j)/'watch.json',row,replace=True)
                    if level==3:
                        reason='No verified training progress for 15 minutes'
            elif now-began>7200:
                reason='Non-training job timed out'
            if reason:
                stop(proc)
            if proc.is_alive():
                continue
            proc.join()
            finished=marker.exists()
            with (self.local/'worker-time.jsonl').open('a') as f:
                f.write(json.dumps(dict(at=stamp(),task=str(marker.relative_to(self.out)),kind=j.kind,
                       seconds=now-began,exit=proc.exitcode,origin=origin,completed=finished,
                       paused=paused,age=watch.age,reason=reason))+'\n')
            del self.active[marker]
            proc.close()
            if finished:
                self.done.add(marker)
            elif not paused:
                directory=self.errors(j)
                attempt=1+len(list(directory.glob('[1-3].json')))
                exc=directory/'latest.json'
                save(directory/f'{attempt}.json',dict(at=stamp(),reason=reason,
                     trace=read(exc) if exc.exists() else None,task=str(marker)))
                print('Failure',marker,attempt,reason,flush=True)
                if attempt>=3:
                    self.failed.add(marker)

    def status(self,ready,ok):
        if time.monotonic()<self.next_report:
            return
        self.next_report=time.monotonic()+30
        training={}
        for p,(proc,w,_,_) in self.active.items():
            if self.jobs[p].age:
                training[str(p.parent.relative_to(self.out))]=dict(pid=proc.pid,age=w.age,
                                             decisions_s=round(self.rates.get(p.parent,0)))
        other=[j for j in self.jobs.values() if not j.age and j.marker not in self.done]
        elapsed=time.monotonic()-self.start
        eta=None
        if self.name=='training':
            # Critical path of the six parallel careers plus fresh scoring and analysis.
            left=[]
            for run in NEW:
                path=depth.path(self.out,run)
                ages=[a for a in GRID if (path/f'cost-{a}.json').exists()]
                age=training.get(str(path.relative_to(self.out)),{}).get('age',0)
                left.append((END-max([age,*ages]))/max(1,self.rates.get(path) or 1000))
            eta=max(left)+max(0,len(other)-15)*72/LIMIT+4000
        if self.name=='confirmation':
            count=len(self.done)-self.resumed
            eta=len(other)*(elapsed/count if count>=LIMIT else 97/LIMIT)+480
        save(self.local/'active.json',dict(at=stamp(),stage=self.name,workers=len(self.active),
             ready=len(ready),generic=self.gate.workers(),completed=len(self.done),
             failed=[str(p) for p in self.failed],training=training,storage_ok=ok,
             estimated_finish=(datetime.now(TZ)+timedelta(seconds=eta)).isoformat(timespec='minutes')
             if eta else None),replace=True)

    def run(self,initial,refresh=None,deadline=core.CLOSE):
        for j in initial:
            self.add(j)
        self.resumed=len(self.done)
        try:
            while True:
                pool.tick()
                ok=pool.safe(self.out,self.limit)
                self.collect(ok)
                if refresh:
                    refresh(self)
                ready=[j for p,j in self.jobs.items() if p not in self.active
                       and p not in self.done and p not in self.failed]
                if not ready and not self.active:
                    break
                if time.time()>=deadline and not self.active:
                    return False
                wanted=demand(len(self.active),len(ready),disk_usage(self.out).free,ok)
                slots=min(self.limit,self.gate.available(wanted))
                if ok and time.time()<deadline:
                    for j in sorted(ready,key=lambda j:not j.age)[:max(0,slots-len(self.active))]:
                        self.launch(j)
                self.status(ready,ok)
                time.sleep(3)
            self.next_report=0
            self.status([],True)
            return not self.failed
        finally:
            for proc,_,_,_ in self.active.values():
                stop(proc)
            self.gate.available(0)
