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
git --no-optional-locks -C "$old" diff --quiet HEAD -- .
export ETA_HANDOFF=operator-approved
case "$1" in
  activate) from=v313; to=v32; mode=migrate; src=$old; dst=$here ;;
  rollback) from=v32; to=v313; mode=rollback; src=$here; dst=$old ;;
  *) exit 64 ;;
esac
exec 9>>"$out/.transition.lock"
flock -n 9 || exit 75
running() { systemctl --user list-units --plain --no-legend 'olympics-eta*.service' | awk '{print $1}'; }
timers() { systemctl --user list-units --plain --no-legend 'olympics-eta*.timer' | awk '{print $1}'; }
# A failed migration leaves both stopped. Rerunning completes reconciliation.
before=$(timers)
service=$(running)
[[ -z $service && ( -z $before || $before == "olympics-eta-observer-$from.timer" ) ]] || exit 75
if [[ -n $before ]]; then
  "$src/timer.sh" stop
fi
for i in {1..48}; do
  service=$(running)
  [[ -n $service ]] || break
  sleep 1
done
idle_units() {
  local service timer
  service=$(running)
  timer=$(timers)
  [[ -z $service && -z $timer ]] || exit 75
}
idle_units
"$here/timer.sh" "$mode"
idle_units
"$dst/timer.sh" start
after=$(timers)
[[ $after == "olympics-eta-observer-$to.timer" ]] || exit 75
