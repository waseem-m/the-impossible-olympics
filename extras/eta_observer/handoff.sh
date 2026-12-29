#!/bin/bash
# Operator only. Never stop a running service. No autostart, scoped to two ETA timers.
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin
[[ ${2:-} == --approved ]] || { echo 'Explicit owner approval required.' >&2; exit 64; }
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
old=$(cd "$here/../../../rl-eta-v313/extras/eta_observer" && pwd -P)
out="$here/../../../rl-eta-observer"
[[ -d "$out" && ! -L "$out" && -O "$out" && $(stat -c %a "$out") == 700 ]] || exit 66
[[ $(git -C "$old" rev-parse HEAD) == 5320a9062d6f9ea78af7aa8aca6eed886157425a ]] || exit 66
git --no-optional-locks -c core.preloadIndex=false -c index.threads=1 -C "$old" diff --quiet HEAD -- .
export ETA_HANDOFF=$$
case "$1" in
  activate) from=v313; to=v321; mode=migrate; src=$old; dst=$here; layout=legacy; undo=rollback ;;
  rollback) from=v321; to=v313; mode=rollback; src=$here; dst=$old; layout=current; undo=restore-current ;;
  *) exit 64 ;;
esac
[[ ! -L "$out/.transition.lock" ]] || exit 66
exec 9>>"$out/.transition.lock"
flock -n 9 || exit 75
running() { systemctl --user list-units --plain --no-legend 'olympics-eta*.service' | awk '{print $1}'; }
timers() { systemctl --user list-units --plain --no-legend 'olympics-eta*.timer' | awk '{print $1}'; }
source_timer=olympics-eta-observer-$from.timer
target_timer=olympics-eta-observer-$to.timer

# Never interpret an unavailable manager as an empty machine, even inside
# a recovery condition where bash suppresses errexit.
quiet() {
  local service timer
  service=$(running) || return 1
  timer=$(timers) || return 1
  [[ -z $service && $timer == "$1" ]]
}
drain() {
  local service
  for i in {1..48}; do
    service=$(running) || return 1
    if [[ -z $service ]]; then quiet "" || return 1; return 0; fi
    sleep 1
  done
  return 1
}
active() {
  local actual
  actual=$(timers) || return 1
  [[ $actual == "$1" ]] && systemctl --user is-active --quiet "$1"
}
recover() {
  local actual
  actual=$(timers) || return 1
  # An unsuccessful RPC can still have completed its operation. Never
  # change a layout underneath either timer or a surviving invocation.
  if [[ -n $actual ]]; then
    active "$source_timer" || active "$target_timer" || return 1
    return 0
  fi
  drain || return 1
  "$here/timer.sh" "$undo" || return 1
  quiet "" || return 1
  "$src/timer.sh" start || return 1
  active "$source_timer"
}
failed() {
  local rc=$?
  trap - EXIT HUP INT TERM
  for attempt in 1 2 3; do
    if recover; then
      echo 'Handoff failed. Exclusive observer timer verified after recovery.' >&2
      exit "$rc"
    fi
    sleep 1
  done
  echo 'Recovery unverified. Check manager and layout before retrying the approved handoff.' >&2
  exit "$rc"
}

before=$(timers)
[[ -z $before || $before == "$source_timer" ]] || exit 75
quiet "$before" || exit 75
# Prove that both the sandbox and the snapshot are usable before stopping
# anything. No writer lock or journal repair on this read-only pass.
if [[ -z $before ]]; then layout=repair; fi
"$here/timer.sh" "preflight-$layout"
quiet "$before" || exit 75
if [[ -n $before ]]; then
  active "$source_timer" || exit 75
  trap failed EXIT
  trap 'exit 75' HUP INT TERM
  "$src/timer.sh" stop
fi
drain || exit 75
"$here/timer.sh" "$mode"
quiet "" || exit 75
"$dst/timer.sh" start
active "$target_timer" || exit 75
trap - EXIT HUP INT TERM
