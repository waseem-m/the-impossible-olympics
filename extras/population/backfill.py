"""Optional **generic** service entry. Run with its original cwd, sys.path and registration.

Keep the two existing coordinators' shared lock, cgroup accounting, training yield and
revision checks. This adds an evaluation sub-allocation inside the generic share only.
"""

import json
import os
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / "rl-population-local"


def split(limit, upstream, target, busy, occupied):
    spare = max(0, limit - upstream)
    requested = min(target, spare)
    # While yielding, the critic gate counts every actual child in the service cgroup.
    new = min(requested, max(0, spare - occupied))
    generic = max(0, spare - max(requested, busy))
    return new, generic


def target():
    stamp = LOCAL / "enabled"
    if not stamp.exists() or time.time() > float(stamp.read_text()):
        return 0
    with sqlite3.connect(f"file:{LOCAL / 'board.sqlite'}?mode=ro", uri=True, timeout=0.1) as con:
        return len(
            con.execute("""SELECT 1 FROM jobs WHERE
          (status='pending' OR status='busy') AND EXISTS
          (SELECT 1 FROM refs WHERE job=jobs.id) LIMIT 8""").fetchall()
        )


def main():
    # Import the exact same generic driver the systemd service already uses.
    sys.path.insert(0, str(ROOT / "rl-depth/extras/fixed_race"))
    from admitted_hpo import LIMIT, Backfill, Gate, runner

    class VisualGate(Gate):
        def demand(self):
            upstream = super().demand()
            try:
                return self.owner_campaign.allocate(upstream)
            except Exception:
                traceback.print_exc()
                return min(LIMIT, upstream + len(self.owner_campaign.visual))

    class Campaign(Backfill):
        def __init__(self, *args):
            super().__init__(*args)
            self.gate = VisualGate(self.gate.root)
            self.gate.owner_campaign = self
            self.visual = {}
            self.healthy = False
            self.cooldown = 0

        def resources(self):
            healthy, usage = super().resources()
            self.healthy = (
                healthy
                and usage["shared"] > 25 * 2**30
                and usage["local"] > 21 * 2**30
                and Path("/mnt/shared").is_mount()
            )
            return healthy, usage

        def allocate(self, upstream):
            # Called inside Gate.lock, immediately before the original admission loop.
            for slot, proc in list(self.visual.items()):
                if proc.poll() is not None:
                    if proc.returncode:
                        self.cooldown = time.time() + 60
                    del self.visual[slot]
            goal = target() if self.healthy and time.time() > self.cooldown else 0
            new, generic = split(LIMIT, upstream, goal, len(self.visual), len(self.active))
            receipt = dict(
                at=time.time(),
                pid=os.getpid(),
                count=new,
                critic_requested=upstream,
                generic=len(self.active),
                generic_budget=generic,
                visual=len(self.visual),
            )
            tmp = LOCAL / "grant.tmp"
            tmp.write_text(json.dumps(receipt))
            tmp.replace(LOCAL / "grant.json")
            for slot in range(new):
                if slot in self.visual or len(self.visual) >= new:
                    continue
                # hpo.score is the existing Gate.workers evaluation-slot token.
                # Keep it on the command line *before and after* exec. Visible module
                # and separate logs identify these as population evaluations.
                with (LOCAL / "evaluation.log").open("ab") as log:
                    self.visual[slot] = subprocess.Popen(
                        [str(HERE / "go"), "-m", "population.scoring", "--slot", "hpo.score", str(slot)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            return LIMIT - generic

    runner.Campaign = Campaign
    runner.main()


if __name__ == "__main__":
    main()
