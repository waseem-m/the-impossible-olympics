#!/bin/bash
# Separate, transient user timer. No daemon reload or production unit changes.
set -euo pipefail
export PATH=/usr/bin:/bin
dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=olympics-eta-observer-v32
# No sidecar timer. Live samples and five-minute reports use the same unit.
# Refuse an overlapping legacy installation or an unscheduled second run.
if [[ ${1:-} == start || ${1:-} == once || ${1:-} == migrate || ${1:-} == rollback || ${1:-} == stop ]]; then
  [[ ${ETA_HANDOFF:-} == operator-approved ]] || { echo 'Use the approved handoff script' >&2; exit 64; }
fi
if [[ ${1:-} == start || ${1:-} == once || ${1:-} == migrate || ${1:-} == rollback ]]; then
  for existing in olympics-eta-observer olympics-eta-observer-v31 olympics-eta-observer-v311 olympics-eta-observer-v312 olympics-eta-observer-v313 "$unit"; do
    active=$(systemctl --user list-units --plain --no-legend "$existing.timer" "$existing.service")
    [[ -z $active ]] || { echo "ETA observer already active" >&2; exit 75; }
  done
fi
if [[ ${1:-} == shadow* ]]; then
  existing=$(systemctl --user list-units --plain --no-legend "olympics-eta*.service" "$unit.timer")
  # A delayed v313 activation may still be pending at second 20. Require its
  # completed health write this minute as well as a quiet service manager.
  now=$(date +%s)
  minute=$(( now/60*60 ))
  live="$dir/../../../rl-eta-observer"
  mark=sampler-health.json
  if (( minute % 300 == 0 )); then mark=health.json; fi
  systemctl --user is-active --quiet olympics-eta-observer-v313.timer || exit 75
  [[ -z $existing && $(stat -c %Y "$live/$mark") -ge $((minute+20)) &&
     $now -ge $((minute+20)) && $now -lt $((minute+32)) ]] || exit 75
fi
opts=(--user --collect --property=CPUWeight=idle --property=CPUQuota=10%
      --property=IOWeight=1 --property=Nice=19 --property=MemoryMax=192M
      --property=RuntimeMaxSec=45s --property=TasksMax=8 --property=UMask=0077)
case "${1:-}" in
  migrate|rollback) exec systemd-run "${opts[@]}" --wait --unit="$unit-$1" "$dir/observe.sh" "$1" ;;
  once) exec systemd-run "${opts[@]}" --wait --unit="$unit-check" "$dir/observe.sh" ;;
  shadow|shadow-sample) exec systemd-run "${opts[@]}" --wait --unit="$unit-$1" "$dir/observe.sh" "$1" ;;
  start) exec systemd-run "${opts[@]}" --unit="$unit" --timer-property=AccuracySec=5s \
    --on-calendar='2026-12-28..30 *:*:20 Asia/Jerusalem' \
    --on-calendar='2026-12-31 00..09:*:20 Asia/Jerusalem' "$dir/observe.sh" cycle ;;
  stop) exec systemctl --user stop "$unit.timer" ;;
  *) echo 'Choose once, start or stop' >&2; exit 64 ;;
esac
