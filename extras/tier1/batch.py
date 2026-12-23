"""Run one finite dependency graph. Single-writer lock, throttle at job boundaries."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from tier1.common import (EXTRAS, SEEDS, HOME, check_space, read, save, stamp)


def job(label, module, *args, needs=()):
    assert label.replace("-", "").replace("_", "").isalnum()
    return dict(name=label, module=module, arguments=list(map(str, args)), needs=list(needs))


def core():
    # Longest prerequisites first. Do not rerun the three Earth Cats.
    return [job(f"{b}-{s}-{a}", "train", b, a, s)
            for a in ("T6", "T5", "T1") for b in ("biped", "cat")
            for s in SEEDS[b] if (b, a) != ("cat", "T1")]


def safe():
    check_space()
    online = [int(p.read_text()) for p in Path("/sys/class/power_supply").glob("A*/online")]
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:")))/2**20
    temperatures = [int((sensor.parent/"temp1_input").read_text())/1000
                    for sensor in Path("/sys/class/hwmon").glob("*/name")
                    if sensor.read_text().strip() == "coretemp"]
    data = dict(celsius=max(temperatures, default=None), ram_gib=round(available, 1),
                load1=round(os.getloadavg()[0], 1), ac=online)
    ok = ((not online or any(online)) and available >= 9 and max(temperatures, default=0) < 96
          and data["load1"] < max(4, .88*len(os.sched_getaffinity(0))))
    return ok, data


def run(tasks, local, workers):
    assert 1 <= workers <= 10
    specs = {x["name"]: x for x in tasks}
    assert len(specs) == len(tasks) and specs
    for k, t in specs.items():
        assert all(a in specs and a != k for a in t["needs"])
    local.mkdir(exist_ok=True, parents=True)
    lock = (local/"queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (local/"plan.json").exists():
        assert read(local/"plan.json") == tasks
    else:
        save(local/"plan.json", tasks)
    pending, live, passed, failed = set(specs), {}, set(), set()
    for k in list(pending):
        if (local/(k+".ok")).is_file():
            pending.remove(k)
            passed.add(k)
    logbook = (local/"events.jsonl").open("a", buffering=1)

    def note(**row):
        logbook.write(json.dumps(dict(at=stamp(), **row))+"\n")

    note(action="queue", pid=os.getpid(), workers=workers, todo=len(pending))
    # Children inherit this descriptor. A replacement queue cannot overlap a surviving child.
    while pending or live:
        for name, (proc, num, start) in list(live.items()):
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if not pid:
                continue
            code = proc.returncode = os.waitstatus_to_exitcode(status)
            record = dict(job=name, attempt=num, exit=code, seconds=round(time.time()-start, 3),
                          cpu_s=round(usage.ru_utime+usage.ru_stime, 3), peak_kib=usage.ru_maxrss)
            note(action="exit", **record)
            save(local/f"{name}.{num}.json", record)
            del live[name]
            if code == 0:
                save(local/(name+".ok"), record)
                passed.add(name)
            elif num == 1 and code in (-signal.SIGKILL, -signal.SIGTERM, 75):
                pending.add(name)
            else:
                failed.add(name)
        for name in list(pending):
            if failed.intersection(specs[name]["needs"]):
                failed.add(name)
                pending.remove(name)
                note(action="blocked", job=name)
        try:
            ok, health = safe()
        except OSError as exc:
            ok, health = False, {"deferred": str(exc)}
        cap = min(workers, int((local/"limit").read_text()) if (local/"limit").exists() else workers)
        if ok and len(live) < cap:
            ready = [k for k, v in specs.items() if k in pending and passed.issuperset(v["needs"])]
            if pending and not ready and not live:
                raise ValueError("Unresolved dependencies")
            for name in ready[:cap-len(live)]:
                task = specs[name]
                attempt = 1+len(list(local.glob(name+".*.log")))
                pending.remove(name)
                if attempt > 2:
                    failed.add(name)
                    note(action="attempt limit", job=name)
                    continue
                command = [sys.executable, "-u", "-m", "tier1."+task["module"], *task["arguments"]]
                with (local/f"{name}.{attempt}.log").open("x") as f:
                    p = subprocess.Popen(command, cwd=EXTRAS, stdin=subprocess.DEVNULL,
                                         stdout=f, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                live[name] = (p, attempt, time.time())
                note(action="launch", job=name, attempt=attempt, pid=p.pid)
        summary = dict(updated=stamp(), queue=os.getpid(), running={k: v[0].pid for k, v in live.items()},
                       pending=len(pending), passed=len(passed), failed=sorted(failed), intake=ok,
                       capacity=cap, resources=health)
        save(local/"status.json", summary, replace=True)
        if live or pending:
            time.sleep(15 if ok else 60)
    note(action="finished", failed=sorted(failed), passed=len(passed))
    if failed:
        raise SystemExit(", ".join(sorted(failed)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", help="'core' or path to a generated finite JSON graph")
    p.add_argument("--state", type=Path, required=True, help="new local control directory")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if os.nice(0) < 12:
        os.nice(12-os.nice(0))
    run(core() if a.plan == "core" else read(a.plan), a.state.resolve(), a.workers)
