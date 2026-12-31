"""Hold only new Population Arena simulations. Standalone restore uses the stdlib.

The Arena's current admission switch must be absent during the hold. An expired
timestamp could enable its post-campaign consumer. No edits to playlists,
imports, the server, jobs, packages, presentation evidence or research databases.
"""
from contextlib import closing
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time

END = 1798698600
RETURN_BY = 1798644600  # December 30 at 17:30 Asia/Jerusalem
UNIT = "olympics-arena-restore"
HELD = "enabled.presentation-held"
CONTROL = "execution-v2"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def flush(path):
    fd = os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, doc):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(json.dumps(doc,sort_keys=True).encode())
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(path)
    flush(path.parent)


def stamp(p):
    info = p.stat()
    check(p.is_file() and not p.is_symlink() and p.read_bytes()==f"{END}\n".encode(),"Changed Arena window")
    return [info.st_dev,info.st_ino,info.st_mode,info.st_uid,info.st_gid,info.st_mtime_ns,
            hashlib.sha256(p.read_bytes()).hexdigest()]


def folders(workspace):
    root = workspace/"rl-presentation-local"/CONTROL
    pop = workspace/"rl-population-local"
    check(all(not p.is_symlink() for p in (root,root.parent,pop,pop/HELD,pop/"enabled")),
          "Unsafe Arena location")
    return root,pop


def held(workspace):
    root,pop = folders(workspace)
    return (not (pop/"enabled").exists() and (pop/HELD).exists() and
            stamp(pop/HELD)==read(root/"arena-hold.json")["stamp"])


def count(pop):
    with closing(sqlite3.connect((pop/"board.sqlite").as_uri()+"?mode=ro",uri=True,timeout=.1)) as db:
        return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))


def hold(workspace, now, watch_ok):
    root,pop = folders(workspace)
    file,backup = pop/"enabled",pop/HELD
    check(watch_ok and now<RETURN_BY and not (root/"arena-restored.json").exists(),
          "Restore watchdog unavailable or hold already expired")
    if held(workspace):
        return
    check(not backup.exists(),"Existing Arena backup")
    registered = stamp(file)
    report = dict(at=now,stamp=registered,deadline=RETURN_BY,prior=count(pop))
    write(root/"arena-hold.json",report)
    # Preserve inode, contents, metadata and ownership. No replacement of another backup.
    os.link(file,backup,follow_symlinks=False)
    flush(pop)
    check(stamp(file)==stamp(backup)==registered,"Arena switch changed during hold")
    file.unlink()
    flush(pop)
    check(held(workspace),"Missing reversible hold")


def restore(workspace, reason):
    root,pop = folders(workspace)
    file,backup = pop/"enabled",pop/HELD
    if not backup.exists():
        return False
    before=read(root/"arena-hold.json")["stamp"]
    check(stamp(backup)==before,"Modified Arena backup")
    if not file.exists():
        os.link(backup,file,follow_symlinks=False)
        flush(pop)
    check(stamp(file)==before,"Refusing to overwrite an independently changed window")
    write(root/"arena-restored.json",dict(at=time.time(),reason=reason,stamp=before))
    backup.unlink()
    flush(pop)
    return True


def reason_to_restore(workspace, now):
    root,pop=folders(workspace)
    if now>=RETURN_BY:
        return "Presentation reserve"
    if (pop/"enabled").exists():
        return "Incomplete operation"
    try:
        report=read(root.parent/"status.json")
        if now>=report["scoring_stop"]:
            return "Measured verification reserve"
    except (OSError,KeyError,TypeError,ValueError):
        pass
    if (root/"terminal.json").exists() or ((root/"protected-only").exists() and (root/"approved.json").exists()):
        return "Scoring disabled"
    try:
        status=read(root/"status.json")
        if (status["mode"]=="presentation" and status["reason"]=="Panel complete"
                and status["active"]==0 and 0<=now-status["at"]<120):
            return "Scoring drained"
    except (OSError,KeyError,TypeError,ValueError):
        pass
    return None


def tick(workspace, now):
    root,pop=folders(workspace)
    if (pop/HELD).exists():
        reason=reason_to_restore(workspace,now)
        if reason:
            return restore(workspace,reason)
    return False


def timer_ok(root):
    installed = root/"arena_restore.py"
    if not installed.is_file() or installed.read_bytes()!=Path(__file__).read_bytes():
        return False
    def unit(prop,kind):
        return subprocess.check_output(["systemctl","--user","show",UNIT+"."+kind,
                                        "-p",prop,"--value"],text=True).strip()
    return (unit("ActiveState","timer")=="active" and unit("UnitFileState","timer")=="enabled"
            and str(installed)+" watch" in unit("ExecStart","service")
            and unit("Result","service")=="success" and int(unit("ExecMainStatus","service"))==0
            and int(unit("ExecMainExitTimestampMonotonic","service"))>0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["status","hold","watch","restore"])
    command=parser.parse_args().action
    source=Path(__file__).resolve()
    workspace=source.parents[2] if source.name=="arena_restore.py" else source.parents[3]
    root,pop=folders(workspace)
    if command=="status":
        print(dict(held=held(workspace),counts=count(pop),watch=timer_ok(root)))
        return
    os.umask(0o077)
    with (root/"arena.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        if command=="watch":
            tick(workspace,time.time())
        elif command=="restore":
            restore(workspace,"Operator release")
        else:
            check(timer_ok(root),"Restore timer not verified")
            grant=read(pop/"grant.json")
            check(0<=time.time()-grant["at"]<15,"Stale dispatcher heartbeat")
            # No shared lock, service restart, PID signal or changes to worker state.
            # Never race the original dispatcher's exists()+read_text() call.
            who=Path("/proc")/str(grant["pid"])/"wchan"
            check("nanosleep" in who.read_text(),"Wait for normal post-admission sleep")
            hold(workspace,time.time(),True)


if __name__=="__main__":
    main()
