#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
work=$PWD
localdir=$(realpath ../../rl-matrix-local)
unit=impossible-olympics-matrix.service
mkdir -p "$localdir" "$HOME/.config/systemd/user"
test -x ../../.venv/bin/python
test -d ../../rl-distill-hpo-local/capacity
test -f ../../rl-depth/extras/results/artifacts/critic-depth-v1/protocol.json
mountpoint -q /mnt/shared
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
Description=Impossible Olympics critic capacity III
After=impossible-olympics-depth.service
StartLimitIntervalSec=1800
StartLimitBurst=5
[Service]
Type=exec
WorkingDirectory=$work
EnvironmentFile=$localdir/env
EnvironmentFile=$(realpath ../../rl-depth-local/worker-limit.env)
ExecStartPre=$work/run -m critic_matrix.campaign release
ExecStart=$work/run -m critic_matrix.campaign
ExecStopPost=$work/run -m critic_matrix.campaign release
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
