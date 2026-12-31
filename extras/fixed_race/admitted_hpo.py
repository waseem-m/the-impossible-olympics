"""Generic PPO backfill during SD-HPO, using the registered generic queue unchanged."""
import os
from pathlib import Path
from time import sleep, time

from hpo import runner
if __package__:
    from .worker_capacity import Gate, LIMIT
else:
    from worker_capacity import Gate, LIMIT


class Backfill(runner.Campaign):
    def __init__(self,*args):
        super().__init__(*args)
        self.gate = Gate(os.environ["OLYMPICS_CAPACITY_DIR"])
        group = next(line.split(":",2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::"))
        with self.gate.lock():
            self.gate.generic_cgroup.write_text(str(Path("/sys/fs/cgroup")/group.lstrip("/")))
        self.yields = self.gate.root/"yield"
        self.yields.mkdir(exist_ok=True)

    def launch(self,key,module,args,block=None,explore=None):
        if module=="hpo.fit":
            marker = self.yields/key
            marker.unlink(missing_ok=True)
            args = (*args[:-1],marker)
        super().launch(key,module,args,block,explore)

    def yield_training(self, count):
        # Let evaluations complete. A training worker exits normally after its
        # next rollout and publishes the same optimizer/RNG recovery packet.
        jobs = sorted(((started,key) for key,(_,_,explore,started) in self.active.items()
                       if explore is not None),reverse=True)
        excess=max(0,len(self.active)-count)
        already={key for _,key in jobs if (self.yields/key).exists()}
        requested=[key for _,key in jobs if key not in already][:max(0,excess-len(already))]
        for key in requested:
            (self.yields/key).touch()
        if requested:
            print(f"Checkpoint yield: budget={count} tasks={','.join(requested)}",flush=True)

    def loop(self):
        reported=0.
        while True:
            self.progress_cache.clear()
            self.collect()
            now=time()
            for path in (self.root/"runs").glob("*"):
                self.progress(path.name)
            ok,usage=self.resources()
            if now>=runner.design.CUTOFF:
                self.yield_training(0)
                self.report("final",usage)
                return
            if now>=runner.design.PACKAGE and "main" not in self.state["packages"]:
                if self.report("main",usage):
                    self.state["packages"].append("main")
            self.validation(now)
            with self.gate.lock():
                budget=LIMIT-self.gate.demand()
                self.yield_training(budget if ok else 0)
                self.workers=max(1,budget)
                if ok:
                    while len(self.active)<budget:
                        if any(self.eval_dispatch(*job) for job in self.scores(now)):
                            continue
                        before=len(self.active)
                        self.training(now)
                        if len(self.active)==before:
                            break
            self.persist()
            if now-reported>=12:
                self.report("status",dict(usage,sd_reserved=LIMIT-budget,generic_budget=budget))
                reported=now
            sleep(3)


if __name__=="__main__":
    # Reuse argument parsing, revision checks, queue, recovery and reporting.
    runner.Campaign=Backfill
    runner.main()
