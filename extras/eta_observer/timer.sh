#!/bin/bash
# Separate, transient user timer. No daemon reload or production unit changes.
set -euo pipefail
export PATH=/usr/bin:/bin
dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=olympics-eta-observer-v321
# No sidecar timer. Live samples and five-minute reports use the same unit.
# Refuse an overlapping legacy installation or an unscheduled second run.
case "${1:-}" in
  shadow|shadow-sample) ;;
  start|stop|once|migrate|rollback|restore-current|preflight-legacy|preflight-current|preflight-repair)
    lock="$dir/../../../rl-eta-observer/.transition.lock"
    [[ ${ETA_HANDOFF:-} == "$PPID" && /proc/$$/fd/9 -ef "$lock" &&
       /proc/$PPID/fd/9 -ef "$lock" ]] || { echo 'Use the approved handoff script' >&2; exit 64; }
    flock -n 9 || exit 75
    if [[ $1 != stop && $1 != preflight-* ]]; then
      active=$(systemctl --user list-units --plain --no-legend 'olympics-eta*.timer' 'olympics-eta*.service')
      [[ -z $active ]] || { echo "ETA observer already active" >&2; exit 75; }
    fi ;;
  *) exit 64 ;;
esac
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
  migrate|rollback|restore-current|preflight-*) exec systemd-run "${opts[@]}" --setenv="ETA_OPERATOR_PID=$PPID" --wait --unit="$unit-$1" "$dir/observe.sh" "$1" ;;
  once) exec systemd-run "${opts[@]}" --setenv="ETA_OPERATOR_PID=$PPID" --wait --unit="$unit-check" "$dir/observe.sh" ;;
  shadow|shadow-sample) exec systemd-run "${opts[@]}" --wait --unit="$unit-$1" "$dir/observe.sh" "$1" ;;
  start) exec systemd-run "${opts[@]}" --unit="$unit" --timer-property=AccuracySec=5s \
    --on-calendar='2026-12-28..30 *:*:20 Asia/Jerusalem' \
    --on-calendar='2026-12-31 00..09:*:20 Asia/Jerusalem' "$dir/observe.sh" cycle ;;
  stop) exec systemctl --user stop "$unit.timer" ;;
  *) echo 'Choose once, start or stop' >&2; exit 64 ;;
esac
