"""Bounded dispatch, receipt recovery and shared worker accounting."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from multiprocessing import get_context
import os
from pathlib import Path
from shutil import disk_usage
import socket
import time
import traceback

from fixed_race.study import CLOSE,safe_resources,token
from tier1.common import read,save,stamp
from .data import LOCAL, receipt,evaluate
from .lease import Lease, LIMIT


def tick():
    addr=os.getenv('NOTIFY_SOCKET')
    if addr:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(b'WATCHDOG=1',addr.replace('@','\0',1))


def safe(out,n):
    return (Path('/mnt/shared').is_mount() and out.resolve().is_relative_to('/mnt/shared') and
            safe_resources(out) and disk_usage(out).free>(21<<30)+(n<<26)
            and disk_usage('/').free>21<<30)


class Dispatch:
    limit=LIMIT

    def __init__(self,out,local=LOCAL):
        self.local=local
        self.out=out
        self.gate=Lease()
        self.count=0

    def __enter__(self):
        self.gate.begin()
        self.executor=ProcessPoolExecutor(max_workers=LIMIT,mp_context=get_context('fork'))
        return self

    def __exit__(self,*args):
        self.executor.shutdown(wait=True,cancel_futures=True)
        self.gate.release()

    def reserve(self,n):
        if n!=self.count:
            self.gate.claim(n)
            self.count=n

    def batch(self,group,work,deadline=CLOSE,*,after=None):
        # A job publishes its last marker atomically. Retry only failed or uncommitted jobs.
        # One optional dependency level. A saved producer may still lack its
        # downstream receipts after a restart. Admit those without replaying it.
        after=after or {}
        jobs={p:(fn,args) for p,fn,args in work if not p.exists()}
        for producer,children in after.items():
            if producer not in jobs:
                assert producer.is_file()
                jobs.update({p:(fn,args) for p,fn,args in children if not p.exists()})
        todo=deque(jobs)
        active={}
        start=last=time.monotonic()
        completed=failures=0
        while todo or active:
            now=time.monotonic()
            tick()
            if time.time()>=deadline:
                todo.clear()
            allowed=min(self.limit,len(todo)+len(active))
            if not safe(self.out,allowed):
                allowed=len(active)
            self.reserve(allowed)
            while todo and len(active)<allowed:
                p=todo.popleft()
                mark=self.out/'errors'/token(str(p))
                if (mark/'3.json').exists():
                    failures+=1
                    continue
                fn,args=jobs[p]
                active[self.executor.submit(fn,*args)]=(p,mark,time.monotonic())
            if now-last>30 or last==start:
                current=dict(at=stamp(),stage=group,completed=completed,remaining=len(todo)+len(active),
                             quarantined=failures,workers=len(active),generic=self.gate.workers(),
                             elapsed_s=now-start,storage_ok=safe(self.out,allowed))
                save(self.local/'active.json',current,replace=True)
                print(current,flush=True)
                last=time.monotonic()
            if active:
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for f in done:
                    p,mark,began=active.pop(f)
                    try:
                        f.result()
                        if not p.exists():
                            raise RuntimeError(f'Missing receipt {p}')
                        completed+=1
                        for child,fn,args in after.get(p,()):
                            if not child.exists() and child not in jobs:
                                jobs[child]=(fn,args)
                                todo.append(child)
                    except Exception as exc:
                        from concurrent.futures.process import BrokenProcessPool
                        if isinstance(exc,BrokenProcessPool):
                            raise
                        trial=1+len(list(mark.glob('*.json')))
                        save(mark/f'{trial}.json',dict(target=str(p),at=stamp(),trace=traceback.format_exc()))
                        print('Retry',trial,p,exc,flush=True)
                        todo.append(p)
                if any(time.monotonic()-s>7200 for _,_,s in active.values()):
                    raise TimeoutError('Unresponsive worker')
            elif todo:
                time.sleep(20)
        self.reserve(0)
        print('Completed',group,completed,'quarantined',failures,flush=True)
        return not failures and all(p.exists() for p in jobs)

    def races(self,stage,roster,names,lookup=None):
        for i in names:
            r=roster[i]
            for n in (1,2):
                source=(lookup or {}).get((stage,n,r['checksum'])) if not r['view'].startswith(('academy','clinic:')) else None
                yield receipt(self.out,stage,n,i),evaluate,(self.out,stage,n,i,r,source)
