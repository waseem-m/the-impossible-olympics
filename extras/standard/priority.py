"""Linux resource guard for finite, resumable jobs on existing local archives."""
import os
from pathlib import Path
import shutil
import time


def free():
    mem=next(int(v.split()[1]) for v in Path("/proc/meminfo").read_text().splitlines()
             if v.startswith("MemAvailable:"))
    return round(mem/2**20,2),round(shutil.disk_usage(".").free/2**30,2)


def idle():
    if os.sched_getscheduler(0)!=os.SCHED_IDLE:
        os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    os.environ.update(CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")


def guard(need=(14,16),timeout=5*3600):
    """Between units. The kernel also yields within each unit, even after admission."""
    idle()
    deadline=time.monotonic()+timeout
    while True:
        mem,disk=free()
        if mem>=need[0] and disk>=need[1]:
            return
        if time.monotonic()>=deadline:
            raise TimeoutError((mem,disk))
        time.sleep(300)


def await_exit(paths,hours=14):
    deadline=time.monotonic()+3600*hours
    waiting=set(map(Path,paths))
    if not waiting:
        return
    print("Required receipts",*(p.name for p in paths),flush=True)
    while waiting:
        for p in waiting.copy():
            if p.exists() and p.stat().st_size:
                code=p.read_text().strip()
                if code!="0":
                    raise RuntimeError((p,code))
                waiting.remove(p)
        if waiting:
            if time.monotonic()>=deadline:
                raise TimeoutError(waiting)
            time.sleep(180)
    guard()
