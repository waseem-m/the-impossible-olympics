#!/bin/bash
# Exercise a genuine unexpected main-process exit on an isolated dummy gate.
set -eu
cd "$(dirname "$0")/.."
d=$(mktemp -d)
touch "$d/sd-finished"
execfile="$PWD/run"
systemd-run --user --unit="olympics-probe-$$" --collect --wait --pipe \
 -p KillMode=control-group -p "Environment=OLYMPICS_CAPACITY_DIR=$d" \
 -p "Environment=OLYMPICS_PYTHON=$(realpath -s ../../.venv/bin/python)" \
 -p "ExecStopPost=$execfile -m finish_line.lease release" -p Restart=on-failure -p RestartSec=1 \
 "$execfile" -c '
import os,sys,subprocess,signal
from finish_line.lease import Lease
g=Lease()
assert g.finished.exists()
g.begin()
if (g.root/"first").exists():
    assert not os.path.exists("/proc/"+(g.root/"first").read_text())
    g.claim(2)
    assert g.demand()==2
    g.release()
    print("Orphan drained, demand reclaimed, restart passed")
else:
    g.claim(20)
    p=subprocess.Popen(["sleep","120"])
    (g.root/"first").write_text(str(p.pid))
    os.kill(os.getpid(),signal.SIGKILL)
'
test -f "$d/sd-finished" && test ! -e "$d/final-owner.json"
