#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
unit="$HOME/.config/systemd/user/impossible-olympics-final-report"
cat > "$unit.service" <<EOF
[Unit]
Description=Refresh matched fixed-distance results from committed receipts
ConditionPathIsMountPoint=/mnt/shared
[Service]
Type=oneshot
EnvironmentFile=$(realpath ../../rl-final-local/env)
WorkingDirectory=$PWD
ExecStart=$PWD/run -m finish_line.report
Nice=19
IOSchedulingClass=idle
CPUQuota=50%
TimeoutStartSec=600
EOF
cat > "$unit.timer" <<EOF
[Unit]
Description=Refresh the classroom and science tables during the final campaign
[Timer]
OnActiveSec=5
OnCalendar=2026-12-26..31 *:00,20,40:00 Asia/Jerusalem
Persistent=true
[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now impossible-olympics-final-report.timer
