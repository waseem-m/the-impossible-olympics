#!/bin/bash
# Install the independent fail-safe first. Never change Arena services or the dispatcher.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$(realpath ../../../rl-presentation-local)/execution-v2"
units="$HOME/.config/systemd/user"
unit=olympics-arena-restore
[[ -d "$units" && ! -L "$root" && -f ../../../rl-population-local/enabled ]]
mkdir -p "$root"
stage=$(mktemp -d)
trap 'rm -f "$stage/$unit.service" "$stage/$unit.timer"; rmdir "$stage"' EXIT
cat > "$stage/$unit.service" <<EOF
[Unit]
Description=Return the original Population Arena simulation authorization
ConditionPathExists=!$root/arena-restored.json
[Service]
Type=oneshot
Nice=19
CPUWeight=idle
IOSchedulingClass=idle
ExecStart=/usr/bin/python3 -B "$root/arena_restore.py" watch
EOF
cat > "$stage/$unit.timer" <<EOF
[Unit]
Description=Check the temporary Population Arena hold
[Timer]
OnCalendar=*-*-* *:*:00
AccuracySec=5s
Persistent=true
Unit=$unit.service
[Install]
WantedBy=timers.target
EOF
copy() {
    [[ ! -L "$2" ]]
    if [[ -e "$2" ]]; then cmp "$1" "$2"; else install -m 600 "$1" "$2"; fi
}
copy arena.py "$root/arena_restore.py"
for kind in service timer; do copy "$stage/$unit.$kind" "$units/$unit.$kind"; done
systemctl --user daemon-reload
systemctl --user enable --now "$unit.timer"
systemctl --user start "$unit.service"
systemctl --user is-active "$unit.timer"
