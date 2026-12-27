#!/bin/bash
# A reversible generic-only drop-in. Never replace a dispatcher with work in flight.
set -euo pipefail
cd "$(dirname "$0")"
home=$(realpath ../../..)
localdir=$home/rl-population-local
unit=impossible-olympics-hpo.service
override=$HOME/.config/systemd/user/$unit.d/zz-population.conf
cap=$home/rl-distill-hpo-local/capacity
test -f "$localdir/board.sqlite"
test -x "$home/rl-hpo/extras/run"
test ! -e "$override"
test -f "$home/rl-depth/extras/fixed_race/admitted_hpo.py"
# Until the existing HPO closeout, permit scoring only when the project has spare slots.
TZ=Asia/Jerusalem date -d '2026-12-31 08:30' +%s > "$localdir/enabled"
(
    flock -w 5 9
    test ! -e "$cap/sd-finished"
    test "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))[-1])' "$cap/sd-demand.json")" = 21
    test "$(cat "$(cat "$cap/generic-cgroup")/cgroup.procs")" = "$(systemctl --user show "$unit" -p MainPID --value)"
    systemctl --user stop "$unit"
) 9>>"$cap/lock"
resume_original(){
    mv "$override" "$localdir/failed-override.txt" || true
    systemctl --user daemon-reload
    systemctl --user start "$unit"
}
trap resume_original ERR
cat >"$override" <<ENV
[Service]
ExecStart=
ExecStart=$home/rl-hpo/extras/run $PWD/backfill.py --local $home/rl-hpo-local --workers 21
ENV
systemctl --user daemon-reload
systemctl --user start "$unit"
sleep 10
systemctl --user is-active --quiet "$unit"
test -f "$localdir/grant.json"
cat "$localdir/grant.json"
