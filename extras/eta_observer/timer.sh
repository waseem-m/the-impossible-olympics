#!/bin/bash
# Separate, transient user timer. No daemon reload or production unit changes.
set -euo pipefail
export PATH=/usr/bin:/bin
dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=olympics-eta-observer
opts=(--user --collect --property=CPUWeight=idle --property=CPUQuota=10%
      --property=IOWeight=1 --property=Nice=19 --property=MemoryMax=192M
      --property=RuntimeMaxSec=45s --property=TasksMax=8 --property=UMask=0077)
case "${1:-}" in
  once) exec systemd-run "${opts[@]}" --wait --unit="$unit-check" "$dir/observe.sh" ;;
  start) exec systemd-run "${opts[@]}" --unit="$unit" --timer-property=AccuracySec=5s \
    --on-active=5s --on-calendar='2026-12-28..30 *:00/5:20 Asia/Jerusalem' \
    --on-calendar='2026-12-31 00..09:00/5:20 Asia/Jerusalem' "$dir/observe.sh" ;;
  stop) exec systemctl --user stop "$unit.timer" ;;
  *) echo 'Choose once, start or stop' >&2; exit 64 ;;
esac
