#!/bin/bash
# Install only the read-only metadata companion for this checkout.
set -eu
umask 077
cd "$(dirname "$0")/.."
extras=$PWD
output=$(realpath "$extras/../../rl-presentation-local")
test -s "$output/supplement/registration.sha256"
test -s "$output/index.html"
test ! -e "$output/sealed"
units="$HOME/.config/systemd/user"
name=olympics-presentation-evidence
mkdir -p "$units"
stage=$(mktemp -d)
trap 'rm -f "$stage/$name.service" "$stage/$name.timer"; rmdir "$stage"' EXIT
cat > "$stage/$name.service" <<EOF
[Unit]
Description=Read-only Olympics presentation summaries
ConditionPathExists=!$output/sealed

[Service]
Type=oneshot
WorkingDirectory=$extras
ExecStart=/usr/bin/python3 -B -m presentation_evidence refresh
UMask=0077
NoNewPrivileges=yes
Nice=19
CPUWeight=idle
CPUQuota=5%
IOSchedulingClass=idle
TimeoutStartSec=480
EOF
cat > "$stage/$name.timer" <<EOF
[Unit]
Description=Refresh verified presentation summaries

[Timer]
OnActiveSec=10s
OnUnitActiveSec=10min
AccuracySec=10s
Unit=$name.service

[Install]
WantedBy=timers.target
EOF
for f in "$name.timer" "$name.service"; do
    if test -e "$units/$f" || test -L "$units/$f"; then
        cmp "$stage/$f" "$units/$f"
    fi
done
for f in "$name.timer" "$name.service"; do
    if ! test -e "$units/$f"; then
        install -m 600 "$stage/$f" "$units/$f"
    fi
done
systemctl --user enable --now "$name.timer"
