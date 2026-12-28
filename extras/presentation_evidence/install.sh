#!/bin/bash
# Modify the dashboard timer only. The existing service and timer files stay intact.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
extras=$PWD
output=$(realpath "$extras/../../rl-presentation-local")
name=olympics-presentation-evidence
units="$HOME/.config/systemd/user"
svc="$units/$name.service"
timer="$units/$name.timer"
drop=80-presentation-refresh-v2.conf
action=${1:-install}
case "$action" in
    install|rollback) ;;
    *) echo "Specify install or rollback" >&2; exit 1 ;;
esac
# Refuse a machine without the approved v1 base units or with relaxed resource controls.
test -s "$output/supplement/registration.sha256"
test -s "$output/index.html"
test ! -e "$output/sealed"
for line in "Type=oneshot" "CPUQuota=5%" "CPUWeight=idle" "Nice=19" "IOSchedulingClass=idle" \
            "ExecStart=/usr/bin/python3 -B -m presentation_evidence refresh" \
            "ConditionPathExists=!$output/sealed"; do
    grep -Fxq "$line" "$svc"
done
grep -Fxq "Unit=$name.service" "$timer"
grep -Fxq "OnUnitActiveSec=10min" "$timer"
for base in "$timer" "$svc"; do
    test ! -L "$base" && test ! -L "$base.d" || exit 1
    test ! -L "$base.d/$drop"
done
stage=$(mktemp -d)
trap 'unlink "$stage/service"; unlink "$stage/timer"; rmdir "$stage"' EXIT
printf '[Service]\nWorkingDirectory=%s\n' "$extras" > "$stage/service"
cat > "$stage/timer" <<'EOF'
[Timer]
OnCalendar=2026-12-29 17:15,30,45,51,56:00 Asia/Jerusalem
OnCalendar=2026-12-29 18:00:00 Asia/Jerusalem
OnCalendar=2026-12-30 05:30,45,51,56:00 Asia/Jerusalem
OnCalendar=2026-12-30 06:00:00 Asia/Jerusalem
OnCalendar=2026-12-30 17:00,30,45,51,56:00 Asia/Jerusalem
OnCalendar=2026-12-30 18:00:00 Asia/Jerusalem
OnCalendar=2026-12-31 08:00,15,21,26,30:00 Asia/Jerusalem
AccuracySec=1s
Persistent=true
EOF
for kind in service timer; do
    dest="$units/$name.$kind.d/$drop"
    if test -e "$dest"; then cmp "$stage/$kind" "$dest"; fi
done
# Roll back only drop-ins created by this exact checkout.
for kind in service timer; do
    dest="$units/$name.$kind.d/$drop"
    if [ "$action" = install ]; then
        mkdir -p "$(dirname "$dest")"
        install -m 600 "$stage/$kind" "$dest.tmp.$$"
        mv "$dest.tmp.$$" "$dest"
    elif test -e "$dest"; then
        unlink "$dest"
    fi
done
systemctl --user daemon-reload
systemctl --user restart "$name.timer"
systemctl --user is-active "$name.timer"
