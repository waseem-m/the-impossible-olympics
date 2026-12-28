#!/bin/bash
# Install a read-only-while-protected timer. No HPO service changes here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
here=$PWD
top=$(realpath ../..)
units=$HOME/.config/systemd/user
root=$top/rl-presentation-local/execution-v2
name=olympics-generic-retirement
[[ -d "$units" && -d "$root" && ! -L "$root" && ! -e "$root/drain.json" && ! -e "$root/retired.json" ]]
[[ "$here" != *%* && "$here" != *$'\n'* ]]
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B - <<'PY'
from pathlib import Path
from presentation_evidence import activation, arena, leases, qualification, handover
from presentation_evidence.safety import require,sha
w=activation.WORKSPACE
root=leases.directory(w)
qualification.verified_tests(w,root)
require(arena.held(w),"Expected existing Arena hold")
installed=root/"arena_restore.py"
require(not installed.is_symlink() and installed.is_file(),"Missing independent backup")
raw=Path(arena.__file__).read_bytes()
if installed.read_bytes()!=raw:
    require(sha(installed)=="22758be57a6aef95c44ce311da3cf101894f0c43a178da6d8d25334373362e62","Unexpected restore script")
    handover.durable(root/"arena-restore-before-retirement.py",installed.read_bytes())
    handover.durable(installed,raw)
require(arena.timer_ok(root),"Arena restoration backstop unavailable")
PY
systemctl --user is-active --quiet olympics-presentation-evidence.timer
stage=$(mktemp -d)
trap 'rm -f "$stage/$name.service" "$stage/$name.timer"; rmdir "$stage"' EXIT
cat >"$stage/$name.service" <<EOF
[Unit]
Description=Retire exploratory HPO only after protected release
ConditionPathExists=!$root/transferred
ConditionPathIsMountPoint=/mnt/shared

[Service]
Type=oneshot
WorkingDirectory=$here
ExecStart=/usr/bin/python3 -B -m presentation_evidence.activation tick
UMask=0077
Nice=18
CPUWeight=idle
IOSchedulingClass=idle
KillMode=process
TimeoutStartSec=infinity
EOF
cat >"$stage/$name.timer" <<EOF
[Unit]
Description=Check the verified Olympics release and retirement journal
ConditionPathExists=!$root/transferred
[Timer]
OnCalendar=*-*-* *:*:00,30
AccuracySec=1s
Persistent=true
Unit=$name.service
[Install]
WantedBy=timers.target
EOF
systemd-analyze --user verify "$stage/$name.service" "$stage/$name.timer"
for kind in service timer; do
    dest="$units/$name.$kind"
    [[ ! -L "$dest" ]]
    if [[ -e "$dest" ]]; then cmp "$stage/$name.$kind" "$dest"; else install -m 600 "$stage/$name.$kind" "$dest"; fi
done
systemctl --user daemon-reload
systemctl --user enable --now "$name.timer"
systemctl --user start "$name.service"
systemctl --user is-active "$name.timer" olympics-arena-restore.timer olympics-presentation-evidence.timer
