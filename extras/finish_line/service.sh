#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
work=$PWD
localdir=$(realpath ../../rl-final-local)
mkdir -p "$localdir" "$HOME/.config/systemd/user"
cat > "$localdir/env" <<EOF
OLYMPICS_PYTHON=$(realpath -s ../../.venv/bin/python)
OLYMPICS_RESERVE_GIB=20
OLYMPICS_CAPACITY_DIR=$(realpath ../../rl-distill-hpo-local/capacity)
PYTHONUNBUFFERED=1
EOF
unit=impossible-olympics-final-$1.service
case $1 in
 screen) after=impossible-olympics-distill-run.service ;;
 campaign) after=impossible-olympics-final-screen.service ;;
 *) exit 1 ;;
esac
cat > "$HOME/.config/systemd/user/$unit" <<EOF
[Unit]
Description=Impossible Olympics final $1
ConditionPathIsMountPoint=/mnt/shared
After=$after
StartLimitIntervalSec=1800
StartLimitBurst=6
[Service]
Type=exec
EnvironmentFile=$localdir/env
WorkingDirectory=$work
ExecStartPre=$work/run -m finish_line.lease release
ExecStart=$work/run -m finish_line.$1
ExecStopPost=$work/run -m finish_line.lease release
Restart=on-failure
RestartSec=45
Nice=9
WatchdogSec=900
TimeoutStopSec=45
KillMode=control-group
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now "$unit"
