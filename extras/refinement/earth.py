"""Long Earth continuations with exact pre-extension replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import subprocess
from time import monotonic, time

from archive_store import artifacts, workspace
from tier1.common import read, save, sha, stamp, versions
from tier1.train import rate, restore, snapshot
from tier1_improvement.earth_extensions import archive_state, equal
from tier1_improvement.fit import Learner, REG, model_for

ARCHIVE = workspace()/"athlete-budget-extensions/extras/results/artifacts"
GRID = {"A": (1000,1250,1500,1750,2000,2250,2500,2750,3000),
        "Leap": (300,400,500,600,700,800,900,1000)}


class TimeLimit(Exception):
    pass


class FullLearner(Learner):
    def train(self):
        super().train()
        age = self.num_timesteps//3000
        if age % 5 == 0 and age < self.checkpoint_ages[-1] and time() >= self.cutoff:
            if age not in self.checkpoint_ages:
                self.persist(age)
            raise TimeLimit


def fit(job):
    kind, name, out, cutoff = job[:4]
    if len(job)==4:
        origin = ARCHIVE/f"earth-extension-{kind.lower()}-v1"/name
        start = 750 if kind=="A" else 225
        boundary, *ages = GRID[kind]
        alternate_rate = None
    else:
        origin,start,grid,alternate_rate=job[4:]
        boundary,*ages=grid
    before, source = archive_state(origin,start)
    target, target_hash = archive_state(origin,boundary)
    spec = before["origin"]
    assert spec == target["origin"] and spec["versions"] == versions()
    m = model_for(spec["seed"],spec["gamma"],spec["lambda"],spec["method"],spec["parent"],
                  start,learner=FullLearner)
    path = out/name
    path.mkdir()
    m.body, m.arm, m.path, m.origin, m.logs = "biped","T1",path,spec,[]
    m.checkpoint_ages, m.cutoff = [boundary,*ages],float("inf")
    restore(m,before)
    m.started = monotonic()
    m.before = m.audit["elapsed_s"]
    started = monotonic()
    try:
        m.learn((boundary-start)*3000,log_interval=None,reset_num_timesteps=False)
        replay = snapshot(m,boundary)
        for field in ("policy","optimizer","updates","step","torch_rng","numpy_rng","origin"):
            assert equal(replay[field],target[field]),(name,field)
        for field in ("poses","first","worlds","used","unbroken","falls","slots","switches"):
            assert replay["totals"][field] == target["totals"][field],(name,field)
        verified=monotonic()-started
        save(path/"resume-validation.json",dict(source=source,target=target_hash,decisions=(boundary-start)*3000,
                                                exact=True,seconds=verified))
        print(stamp(),name,"resume exact",monotonic()-started,flush=True)
        m.cutoff = cutoff
        if kind=="A":
            m.lr_schedule = lambda _: rate("biped","T1",1.-m.num_timesteps/9_000_000)
        elif alternate_rate is not None:
            m.lr_schedule = lambda _: alternate_rate
        if time() < cutoff:
            try:
                m.learn((ages[-1]-boundary)*3000,log_interval=None,reset_num_timesteps=False)
            except TimeLimit:
                pass
        age=m.num_timesteps//3000
        assert m._n_updates == age*10
        assert sha(path/f"age-{age:03}"/"resume.pt")==read(path/f"age-{age:03}"/"complete.json")["resume"]
        item=dict(name=name,origin=spec,age=age,seconds=monotonic()-started,
                  verification_seconds=verified,verification_commands=(boundary-start)*3000,
                  new_commands=(age-boundary)*3000, complete=age==ages[-1])
        save(path/"done.json",item)
        print(stamp(),name,age,item["seconds"],flush=True)
        return item
    finally:
        m.env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=GRID)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    out=artifacts("three-hour-earth-"+a.kind.lower(),expected=1<<29)
    out.mkdir()
    names=([f"A-cell{i}-{s}" for i in (0,1) for s in REG["A_seeds"]] if a.kind=="A"
           else [f"seed-{s}" for s in REG["C_seeds"]])
    save(out/"registration.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        kind=a.kind, ages=GRID[a.kind], jobs=names, training_cutoff_unix=a.cutoff,
        learning_rate="Tier 1 9M schedule: constant .0001 to age 1000, linear to .00001"
        if a.kind=="A" else "retain constant .00006",started=stamp()))
    began=monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        results=list(pool.map(fit,[(a.kind,n,out,a.cutoff) for n in names]))
    save(out/"complete.json",dict(seconds=monotonic()-began,results=results,finished=stamp()))


if __name__=="__main__":
    main()
