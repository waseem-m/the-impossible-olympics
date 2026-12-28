"""Private metadata companion. No worker, experiment, gate or publication commands."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

from . import display, freeze, panel, roster
from .safety import data, local_output, require, sha

WORKSPACE = Path(__file__).resolve().parents[3]


def prepare(workspace):
    root=local_output(workspace)/"supplement"
    spec=panel.design(workspace,roster.build(workspace))
    panel.validate_registration(workspace,spec)
    seal=panel.stage(workspace,spec)
    require(sha(root/"registration.json")==seal,"Registration changed")
    return dict(registration=seal,admitted=0,**spec["budget"])


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","refresh","status"])
    cmd=parser.parse_args().action
    if cmd=="status":
        root=WORKSPACE/"rl-presentation-local"
        result=data(root/"status.json")
        result["scoring_stop"]=freeze.scoring_stop(root)
        result["snapshots"]=freeze.outcomes(root)
        if (root/"research/status.json").is_file():
            result["research"]=data(root/"research/status.json")
        if (root/"sealed").is_file():
            result["sealed"]=data(root/"sealed")
    else:
        # Small metadata updates only. Keep a burst margin on the Linux partition.
        require(shutil.disk_usage(WORKSPACE).free > 26*(1<<30),"Preserve operational reserves")
        with (local_output(WORKSPACE)/"refresh.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=prepare(WORKSPACE) if cmd=="prepare" else display.refresh(WORKSPACE)
    if cmd=="refresh" and (WORKSPACE/"rl-presentation-local/execution-v2/final-followups").is_dir():
        # Separate optional metadata after the verified page has committed.
        # The observer is read-only on official sources and never schedules work.
        try:
            from . import followups
            result["followups"]=followups.observe(WORKSPACE)
        except Exception as exc:
            result["followups"]={"warning":str(exc)}
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
