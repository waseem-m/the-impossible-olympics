#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
work=$PWD
localdir=$(realpath ../../rl-depth-local)
mkdir -p "$localdir" "$HOME/.config/systemd/user"
test -x ../../.venv/bin/python
test -d ../../rl-distill-hpo-local/capacity
test -f ../../rl-critic/extras/results/artifacts/critic-capacity-v1/complete.json
mountpoint -q /mnt/shared
unit=impossible-olympics-depth.service
if systemctl --user is-active --quiet "$unit"; then
  echo "Already running. No restart."
  exit 0
fi
cat > "$localdir/env" <<EOF
OLYMPICS_PYTHON=$(realpath -s ../../.venv/bin/python)
OLYMPICS_RESERVE_GIB=20
OLYMPICS_CAPACITY_DIR=$(realpath ../../rl-distill-hpo-local/capacity)
PYTHONUNBUFFERED=1
EOF
cat > "$HOME/.config/systemd/user/$unit" <<EOF
[Unit]
Description=Impossible Olympics critic depth follow-up
After=impossible-olympics-critic.service
StartLimitIntervalSec=1800
StartLimitBurst=5
[Service]
Type=exec
WorkingDirectory=$work
EnvironmentFile=$localdir/env
ExecStartPre=$work/run -m critic_depth.campaign release
ExecStart=$work/run -m critic_depth.campaign
ExecStopPost=$work/run -m critic_depth.campaign release
WatchdogSec=900
KillMode=control-group
Nice=12
Restart=on-failure
RestartSec=60
TimeoutStopSec=60
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now "$unit"
