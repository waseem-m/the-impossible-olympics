#!/usr/bin/env bash
# Linux entry points. All paths are relative to this copy of finals.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
JOBS="${JOBS:-4}"
PAPER_PYTHON="${PAPER_PYTHON:-python3}"
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then echo "JOBS must be positive" >&2; exit 2; fi

describe_commands() {
  cat <<'USAGE'
Use bash tools/reproduce.sh COMMAND from a Linux copy of the package.

  verify      Read-only analysis on saved evidence using Python 3, no simulator
  tests       Dependency, simulator, learning and replay unit tests
  replay      Rebuild the first example from raw MuJoCo XML and actor weights
  replay-all  Rebuild both trained cohorts on both start panels, without learning
  summarize   Recompute paired estimates and training ledger using saved records
  live        Run headless SDL display and replay checks for five durations
  gallery     Rebuild all figures, the player data and the timed speaker notes
  paper       Build the Word report and printable guide, then render and inspect PDF
  render      Re-simulate the show and encode the films in an empty video directory
  race        Train and evaluate the main 12.8 s study and four algorithms
  followups   Train and evaluate the method checks, replication and reward study
  walkers     Train and evaluate all six biped families from the new study
  endurance   Train the 20 s trio sets and test all Live durations after walkers
  fresh       Run the complete research sequence in a source-only tree

The last five commands involve substantial training. Run these only in a separate
source tree. JOBS controls concurrent single-thread trials, default 4. The
fresh command ends with verified results. Use render, gallery and paper for media.
USAGE
}

require_work_copy() {
  if [[ -e SHA256SUMS || -e report/Impossible_Olympics.pdf ]]; then
    echo "This is a published snapshot. Rebuild in a separate working copy as described in REPRODUCE.md." >&2
    exit 1
  fi
}

verify_evidence() {
  args=()
  [[ ! -f SHA256SUMS ]] || args+=(--files)
  [[ ! -f stadium/video/stride.mp4 ]] || args+=(--videos)
  python3 -B verify.py "${args[@]}"
}

check_installation() {
  ./run tools/packages.py
  ./run protocol.py
  ./run -m unittest checks -v
  ./run -m unittest discover -s tests -v
}

run_race_study() {
  ./run protocol.py
  ./run batch.py grid advance screen -j "$JOBS"
  sha256sum -c design/study-selection.sha256
  sha256sum -c design/comparison-selection.sha256
  ./run batch.py study compare -j "$JOBS"
  ./run crossed.py -j "$JOBS"
  ./run results.py study compare train
  ./run audit.py --full
  python3 -B verify.py --original
}

run_followups() {
  ./run diagnostics.py -j "$JOBS"
  ./run exploration.py -j "$JOBS"
  ./run variance.py -j "$JOBS"
  ./run gauges.py -j "$JOBS"
  ./run cadence.py -j "$JOBS"
  ./run components.py -j "$JOBS"
  ./run mc_extension.py -j "$JOBS"
  ./run replicate.py plan train evaluate summarize -j "$JOBS"
  ./run tools/interpret.py
  ./run tools/posture.py
  ./run banks.py -j "$JOBS"
  ./run credit.py -j "$JOBS"
}

run_walker_study() {
  ./run walk.py -j "$JOBS"
  ./run steps.py -j "$JOBS"
  ./run walker_select.py shortlist scale step -j "$JOBS"
  ./run stability.py parents stability repeat -j "$JOBS"
  ./run upright.py -j "$JOBS"
  ./run windows.py -j "$JOBS"
  ./run walker_select.py confirm -j "$JOBS"
  ./run walker_select.py test -j "$JOBS"
  ./run walker_select.py export
  ./run tools/selection_path.py
  ./run walker_transfer.py
  ./run grip.py -j "$JOBS"
  ./run reliability.py -j "$JOBS"
  ./run walker_replication.py -j "$JOBS"
}

run_longer_study() {
  ./run endurance.py -j "$JOBS"
  ./run lengths.py -j "$JOBS"
}

recompute_tables() {
  ./run results.py study compare train
  ./run replicate.py summarize
  ./run tools/interpret.py
  ./run tools/posture.py
  ./run banks.py --summarize
  ./run credit.py --summarize
  ./run walker_replication.py --summarize
  python3 -B tools/ledger.py
  ./run audit.py --full
  verify_evidence
}

render_media() {
  if [[ -e generated/display/20-81001 ]]; then
    echo "Preserve the existing display proof and render in a fresh working copy." >&2
    exit 1
  fi
  if compgen -G "stadium/video/*.mp4" > /dev/null || compgen -G "generated/showreel/*.mp4" > /dev/null; then
    echo "The video destination must be empty to preserve previous films." >&2
    exit 1
  fi
  ./stadium/run film.py
  ./stadium/run film.py --methods
  ./stadium/run preview.py
  for shot in {0..10}; do ./stadium/run movie.py "$shot"; done
  ./stadium/run finish.py
  ./stadium/run finish.py --cups
  ./stadium/run sideshow.py film
  ./stadium/run rewards.py film
  ./live/run stride.py
  ./stadium/run verify_stride.py
  ./run tools/stride_trace.py
  ./live/play --duration 20 --seed 81001 --smoke --proof
  python3 -B tools/live_gallery.py
  ./live/run recording.py cup
  ./live/run recording.py legs
  python3 -B verify.py --videos
}

build_gallery() {
  python3 -B tools/report_values.py
  ./run tools/figures.py
  ./run classroom/records.py
  node tools/chapters.cjs
  node tools/playback.cjs
  node tools/guide.cjs
  "$PAPER_PYTHON" tools/typecheck.py
}

build_paper() {
  mkdir -p generated/proof/main
  "$PAPER_PYTHON" paper/cues.py
  "$PAPER_PYTHON" paper/report.py
  local profile
  profile="$(mktemp -d)"
  "${SOFFICE:-soffice}" -env:UserInstallation="file://$profile" --headless --convert-to pdf \
    --outdir generated/proof/main generated/proof/Impossible_Olympics.docx
  "$PAPER_PYTHON" paper/stats.py generated/proof/main
  "$PAPER_PYTHON" paper/validate.py
  python3 -B tools/report_values.py --pdf generated/proof/main/Impossible_Olympics.pdf
}

case "${1:-help}" in
  help|-h|--help) describe_commands; exit 0 ;;
  verify) verify_evidence; exit 0 ;;
  tests) check_installation; exit 0 ;;
  replay) ./run tools/replay.py; exit 0 ;;
  replay-all) ./run tools/replay.py --all -j "$JOBS"; exit 0 ;;
  live)
    if [[ -e generated/display/20-81001 || -e SHA256SUMS ]]; then
      ./live/play --duration 20 --seed 81001 --smoke
    else
      ./live/play --duration 20 --seed 81001 --smoke --proof
      python3 -B tools/live_gallery.py
    fi
    for duration in 40 60 80 100; do ./live/play --duration "$duration" --seed 81001 --smoke; done
    ./live/run benchmark.py
    exit 0 ;;
esac
require_work_copy
case "$1" in
  summarize) recompute_tables ;;
  gallery) build_gallery ;;
  paper) build_paper ;;
  render) render_media ;;
  race) run_race_study ;;
  followups) run_followups ;;
  walkers) run_walker_study ;;
  endurance) run_longer_study ;;
  fresh)
    if [[ -e evidence || -e live/roster ]]; then
      echo "fresh requires an empty source checkout" >&2
      exit 1
    fi
    check_installation
    run_race_study
    run_followups
    run_walker_study
    run_longer_study
    recompute_tables ;;
  *) describe_commands >&2; exit 2 ;;
esac
