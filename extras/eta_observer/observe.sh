#!/bin/bash
# Run only this observer with a private network, PID and filesystem namespace.
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin
code=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd -- "$code/../../.." && pwd -P)
mode=${1:-observe}
case "$mode" in
  observe|cycle|shadow|shadow-sample|migrate|rollback) ;;
  fixture|fixture-sample|probe|fixture-migrate|fixture-rollback) root=$(realpath -e -- "$2")
    [[ "$root" == /tmp/eta-fixture.* && -f "$root/.fixture" ]] || exit 66 ;;
  *) exit 64 ;;
esac
out="$root/rl-eta-observer"
case "$mode" in
  shadow|shadow-sample) out="$root/rl-eta-observer-shadow-v32" ;;
esac
[[ -d $out && ! -L $out && -O $out ]] || exit 66
[[ $(stat -c %a "$out") == 700 ]] || exit 66
args=(--unshare-all --die-with-parent --new-session --clearenv
      --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64
      --ro-bind "$code" /tool/eta_observer --bind "$out" /output
      --dir /input --setenv LC_ALL C.UTF-8 --setenv TZ Asia/Jerusalem)
mount_meta() {
  local src=$root/$1
  if [[ -e "$src" ]]; then
    [[ ! -L $src && $(realpath -e "$src") == "$src" ]] || exit 66
    args+=(--ro-bind "$src" "/input/$1")
  fi
}
sample=False
if [[ "$mode" == cycle && $(( 10#$(date +%M) % 5 )) != 0 || "$mode" == *-sample ]]; then
  sample=True
fi
mount_meta rl-correction-local/grant.json
if [[ "$sample" == False ]]; then
for item in status.json forecast.jsonl r41/status41.json r41/publication-intent.json \
  posted.json post-failure.json release-authority.json hold receipts scientific-correction-v2; do
  mount_meta "rl-correction-local/$item"
done
fi
for item in status.json refresh-cost.json execution-v2/{arena-hold.json,transferred} \
  final-endpoint-diagnostic-v1/authorization/{review,trial}.json execution-v2/{status.json,monitor.json,retired.json,final-followups/status.json,terminal.json,protected-only,approved.json,first-verified.json,panel-drained.json,arena-restored.json} \
  final-endpoint-diagnostic-v1/{status.json,withdrawn,protected-only,reports/{1,2,3,4}/verified.json}; do
  mount_meta "rl-presentation-local/$item"
done
entry="from eta_observer.app import main; main(sample_only=$sample)"
if [[ "$mode" == fixture* ]]; then entry="from eta_observer.app import main; main(fixture=True,sample_only=$sample)"; fi
if [[ "$mode" == *migrate || "$mode" == *rollback ]]; then
  entry="from eta_observer.app import convert; convert('${mode#fixture-}')"
fi
if [[ "$mode" == probe ]]; then
  entry='from eta_observer.test_isolation import probe; probe()'
fi
ulimit -t 5
exec /usr/bin/chrt --idle 0 /usr/bin/ionice -c3 /usr/bin/nice -n19 /usr/bin/bwrap \
  "${args[@]}" --remount-ro / -- /usr/bin/python3 -I -B -S -c "import sys; sys.path.insert(0,'/tool'); $entry"
