# Independent campaign ETA observer

This companion estimates when the December 2026 replication and presentation evidence will be ready. It has no scheduling or release role. The existing estimator and all official deadline checks remain in force.

Open `rl-eta-observer/index.html` in the workspace. Reload for the latest estimate. `STATUS.md` contains the same tables. Check the data timestamp and `health.json` if a report looks stale. The JSON outputs are private operational records and stay outside Git.

## Deployment and rollback

Use the dedicated feature worktree directly below the research workspace. The local registrations and status sensors must already exist. The observer expects Linux, user systemd, Python 3.12 with timezone data, util-linux and working unprivileged Bubblewrap namespaces.

Run from the worktree's `extras` directory.

```bash
chrt --idle 0 ionice -c3 /usr/bin/python3 -B -m unittest discover -s eta_observer -t .
mkdir -m 700 -p ../../rl-eta-observer
./eta_observer/timer.sh once
cat ../../rl-eta-observer/health.json
./eta_observer/timer.sh start
systemctl --user list-timers olympics-eta-observer.timer
```

Run the isolated tests before using live metadata. The probe uses a disposable fixture and attempts forbidden writes inside its own namespace. An unavailable sandbox must stop installation. Never run the reader directly against the host. The wrapper mounts selected inputs and the source read-only, hides the production database directories, isolates networking and processes, and permits output only under the private observer directory. A Python audit hook also denies database connections, process launches, network sockets and reading checkpoints. The only directory enumeration is a bounded check of numeric marker names for 14 registered Access histories.

The transient timer starts one observation and then runs every five minutes through the presentation window, Israel time. It requires the same worktree location and user manager. After a reboot or user-manager restart, run the checks and start the timer again if needed. No persistent service installation or production reload is required. Keep the worktree on its tested revision. For rollback use `./eta_observer/timer.sh stop` and let any observation finish. The only affected unit is the observer timer.

The timer uses idle scheduling, low I/O priority, a 10% single-core CPU cap, a 192 MiB memory cap and a 45-second timeout. A nonblocking private lock prevents overlap. No simulation worker or admission lease is requested. Incomplete metadata, mismatched registrations and stale grants can withhold a forecast. If an input cannot be read, the last valid snapshot remains available and health records the failed refresh. Local history is append-only. A partial last record is excluded and marked on the next append.

## Reading estimates

- `latest.json` contains timestamps in Unix seconds, workload assumptions, deadlines, projected milestones, per-route finishes and changes since the previous observation. `forecast.jsonl` retains successive issues. `cache.json` contains the derived schedule and timing metadata. No weights or evaluation outcomes are copied.
- `accuracy.json` contains the fixed December 28 audit replay, chronological train and holdout scores at 30, 60 and 120 minutes, and prospective accuracy as observations mature. The rolling windows overlap. Rates are decisions per wall second. Percentage errors omit zero-progress windows while absolute errors retain them. The historical workload baseline estimates effective training-worker throughput. The full dependency model can only be scored prospectively because earlier snapshots lack individual job ages and rosters.
- The short forecast uses the predictor with lowest median absolute percentage error on the earlier two thirds, bounded by the next half-hour of scheduled training. The legacy ETA is displayed for comparison. The observer does not execute the legacy status command, which also performs admission and release work.
- Milestones come from a discrete-event schedule with ranked work, individual careers, fork and join barriers, aggregate reset progress cross-checked with individual markers, and registered measurement, confirmation and reporting tasks. Receipts inform progress only. Official acceptance still belongs to the original services. Registration files replace provisional workload counts as they become available. Occupied slots and instantaneous task ages can differ between source timestamps. Remaining service for partly evaluated batches is rounded to complete batches.
- Central estimates assume no Critic I extension until the registered decision is visible. A positive route reallocates 48 deep increments to Critic I. All five schedules conserve 510 measurements and 69 full-length training equivalents across 42 careers. Historical throughput priors are per-career medians for Final and Critic I and III. Critic II priors use the available recorded partial increments because resumed intervals can omit elapsed time. Recent matching samples displace these priors. Completed old histories cannot set the speed of unrelated work.
- The range combines shared historical half-hour fluctuations, evaluation service variation, explicit slower and faster cases, unsealed roster sensitivity and unresolved branches. It is an uncalibrated envelope. No probabilities are assigned to branch outcomes, permission changes, failures, future Arena demand or missed deadlines. Attribution holds the current remaining work fixed while replacing previous assumptions one group at a time. Changes in workload and elapsed time enter the first component.
- Supplemental projections are conditional on protected closure, verified retirement, qualification, the trial and dashboard/Arena conditions. The starting cost assumptions include five minutes for transfer, 20 for qualification, 4.02 worker-hours for the panel and 1.338 for the diagnostic, with batching, sequential groups and review allowances. Observed rates update these estimates. The 12 cohorts share deployments. The four diagnostic groups require cumulative verification. A time shown beyond a cutoff indicates a projected shortfall and confers no permission to continue.
