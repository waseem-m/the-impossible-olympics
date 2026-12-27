#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
work=$PWD
localdir=$(realpath ../../rl-critic-local)
mkdir -p "$localdir" "$HOME/.config/systemd/user"
test -x ../../.venv/bin/python
test -d ../../rl-distill-hpo-local/capacity
test -f ../../rl-final/extras/results/artifacts/final-robustness-v1/protocol.json
mountpoint -q /mnt/shared
unit=impossible-olympics-critic.service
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
Description=Impossible Olympics critic capacity after the final campaign
After=impossible-olympics-final-campaign.service
StartLimitIntervalSec=1800
StartLimitBurst=5
[Service]
Type=exec
WorkingDirectory=$work
EnvironmentFile=$localdir/env
ExecStartPre=$work/run -m critic_study.campaign release
ExecStart=$work/run -m critic_study.campaign
ExecStopPost=$work/run -m critic_study.campaign release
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
