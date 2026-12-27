#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
node=$(command -v node)
test -s ../../../rl-population-local/metrics.json
for pair in 'player server' 'import refresh --watch' 'release release' 'exhibitions after'; do
  unit=olympic-arena-${pair%% *}.service
  cat > "$HOME/.config/systemd/user/$unit" <<UNIT
[Unit]
Description=Population Arena ${pair%% *}
[Service]
Environment="POP_NODE=$node"
ExecStart=$PWD/go -m population.${pair#* }
Restart=on-failure
RestartSec=30
Nice=12
[Install]
WantedBy=default.target
UNIT
done
systemctl --user daemon-reload
systemctl --user enable --now olympic-arena-{player,import,release,exhibitions}.service
