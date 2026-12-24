"""Two isolated protected-control experiments using frozen Biped policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import fmean
import subprocess
from time import monotonic

import mujoco as mj
import numpy as np

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import contestant
from refinement.evaluation import earth_trial, records
from refinement.residual import CorrectionLane, EARTH_PARENT, SWITCH_PARENT, fit, trial
from tier1.common import read, save, sha, stamp, write_csv
from tier1.lane import schedule

SEEDS = (193101, 193102, 193103)
CALIBRATION = range(98501000, 98501008)
DEV = range(98501100, 98501112)
TEST = range(98501200, 98501224)
AGES = (75, 150, 300, 500)
SWITCH_EVENTS = ("earth", "to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")


class PositionLane(CorrectionLane):
    """Hold a relative joint target over 4 substeps, with the original command at entry."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        m = self.model
        joints = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[joints]
        self.v = m.jnt_dofadr[joints]
        self.gear = m.actuator_gear[:, 0].copy()
        assert np.all(self.gear == 100)
        self.gain = float(self.variant.removeprefix("pd")) if self.variant.startswith("pd") else 0.
        # Each target displacement for zero initial velocity is at most 1/gain radians.
        # Derivative gain is proportional to the square root of position gain.
        self.damp = .04 * np.sqrt(self.gain)
        self.first_error = 0.
        self.limit = self.commands = 0
        self.applied_work = 0.
        self.target_outside = self.targets = 0
        self.ranges = m.jnt_range[joints]

    def integrate(self):
        if not self.gain:
            return super().integrate()
        m, d = self.model, self.data
        u = d.ctrl.copy()
        q, v = d.qpos[self.q].copy(), d.qvel[self.v].copy()
        target = q + (u + self.damp*v)/self.gain
        self.target_outside += int(((target < self.ranges[:, 0]) | (target > self.ranges[:, 1])).sum())
        self.targets += len(target)
        self.work = self.slip = 0.
        for substep in range(self.skip):
            feedback = u - self.gain*(d.qpos[self.q]-q) - self.damp*(d.qvel[self.v]-v)
            if not substep:
                self.first_error = max(self.first_error, float(np.abs(feedback-u).max()))
            self.limit += int((np.abs(feedback) > 1.).sum())
            self.commands += len(feedback)
            d.ctrl[:] = feedback.clip(-1, 1)
            mj.mj_step(m, d)
            self.applied_work += float(np.maximum(0., d.actuator_velocity*d.actuator_force).sum())*m.opt.timestep


class TimingLane(CorrectionLane):
    """One law per paired lane, with equal seven-second doses and different onset allocation."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.allocation = self.variant
        self.variant = "gated"

    def _new_window(self):
        super()._new_window()
        # Two lanes per law in each window. All laws finish before the horizon.
        slot = (self.lane + self.window + self.seed_id) % 6
        event = ("to_moon", "to_ice", "to_leg")[slot//2]
        key = 98510000 + self.seed_id*20001 + 6*self.window + slot
        onset = None if self.allocation == "uniform" else (3 + (key % 3) if slot % 2 == 0 else 9 + (key % 3))
        self.tape, _, _ = schedule("biped", key, event, onset=onset)


def position_calibration(parent):
    baseline = [earth_trial(contestant(parent), parent, k) for k in CALIBRATION]
    data = {"direct": baseline, "presets": {}}
    for gain in (.5, 1., 2., 4.):
        rows = []
        for k, ref in zip(CALIBRATION, baseline):
            zero = lambda _: np.zeros(6, dtype="f")
            captured = []

            def factory(*a, **kw):
                e = PositionLane(*a, **kw)
                captured.append(e)
                return e

            row = trial(parent, EARTH_PARENT, k, "earth", zero, f"pd{gain}", factory=factory)
            e, = captured
            assert row["start"] == ref["start"] and e.first_error == 0
            rows.append(dict(**row, first_error=e.first_error, limit=e.limit/e.commands,
                             targets_outside=e.target_outside/e.targets, applied_work=e.applied_work))
        data["presets"][str(gain)] = rows
    for gain in sorted(data["presets"], key=float, reverse=True):
        rs = data["presets"][gain]
        if (sum(r["survive"] for r in rs) >= sum(r["survive"] for r in baseline)-1
                and fmean(r["metres"] for r in rs) >= .95*fmean(r["metres"] for r in baseline)
                and fmean(r["limit"] for r in rs) <= .10
                and fmean(r["targets_outside"] for r in rs) <= .25):
            return f"pd{gain}", data
    return None, data


def crosscheck(record, name, kind):
    for k in CALIBRATION:
        for event in ("earth",) if kind == "position" else SWITCH_EVENTS:
            ref = earth_trial(contestant(record), record, k, event)
            factory = PositionLane if kind == "position" else TimingLane
            row = trial(record, name, k, event, arm="direct" if kind == "position" else "uniform",
                        factory=factory)
            assert all(ref[label] == row[label] for label in ("metres", "start", "trace", "commands"))


def run_fit(job):
    kind, spec, path, cutoff = job
    factory = PositionLane if kind == "position" else TimingLane
    return fit((spec, path, cutoff), factory=factory, ages=AGES)


def score(job):
    kind, spec, path, age, keys = job
    factory = PositionLane if kind == "position" else TimingLane
    events = ("earth",) if kind == "position" else SWITCH_EVENTS
    act = None if path is None else actor(path)
    start = monotonic()
    outputs = [trial(spec["record"], spec["parent"], k, event, act, spec["variant"], factory=factory)
               for event in events for k in keys]
    return dict(seed=spec["seed"], variant=spec["variant"], age=age, rows=outputs,
                sha256=None if path is None else sha(path), seconds=monotonic()-start)


def run(kind, workers, cutoff):
    name = EARTH_PARENT if kind == "position" else SWITCH_PARENT
    record = records([name])[name]
    out = artifacts(f"overnight-{kind}", expected=512<<20)
    out.mkdir()
    clock = monotonic()
    reg = dict(kind=kind, code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
               started=stamp(), calibration=list(CALIBRATION), development=list(DEV), independent=list(TEST),
               parent=record, ages=(0,*AGES), train_config="6x500; PPO .00003, .99/.95 150x10, native command residual",
               rule="Report all matched fixed checkpoints; compare final with frozen parent and control")
    save(out/"preflight-registration.json",reg)
    crosscheck(record, name, kind)
    if kind == "position":
        chosen, calibration = position_calibration(record)
        save(out/"calibration.json", calibration)
        if chosen is None:
            save(out/"complete.json", dict(reason="no preset passed frozen parity and target checks",
                                          seconds=monotonic()-clock, finished=stamp()))
            return
        variants = ("direct", chosen)
    else:
        variants = ("uniform", "edge")
    specs = [dict(seed=s, variant=v, parent=name, record=record, scales=None) for s in SEEDS for v in variants]
    save(out/"registration.json",dict(**reg, jobs=specs))
    directory = lambda s: out/f'{s["seed"]}-{s["variant"]}'
    with ProcessPoolExecutor(workers) as p:
        fits = list(p.map(run_fit, [(kind,s,directory(s),cutoff) for s in specs]))
        common = [age for age in (0, *AGES)
                  if all((directory(s)/f"age-{age:03}/complete.json").is_file() for s in specs)]
        assert common
        end = common[-1]
        dev = [(kind,s,directory(s)/f"age-{age:03}/policy.pt",age,DEV) for s in specs for age in common]
        refs = [dict(seed=0, variant=v, parent=name, record=record, scales=None)
                for v in (variants if kind=="position" else variants[:1])]
        test = [(kind,s,directory(s)/f"age-{end:03}/policy.pt",end,TEST) for s in specs]
        test += [(kind,s,None,None,TEST) for s in refs]
        for panel, jobs in (("development", dev), ("independent", test)):
            ledger = list(p.map(score,jobs))
            saved, reference = [], {}
            for scored in ledger:
                for r in scored["rows"]:
                    assert reference.setdefault((r["key"],r["event"]),r["start"]) == r["start"]
                for event in dict.fromkeys(r["event"] for r in scored["rows"]):
                    rows = [r for r in scored["rows"] if r["event"]==event]
                    saved.append(dict(seed=scored["seed"],variant=scored["variant"],age=scored["age"],event=event,
                         n=len(rows),finishes=sum(r["survive"] for r in rows),metres=fmean(r["metres"] for r in rows),
                         d2=fmean(r["d2"] for r in rows),mid_speed=fmean(r["mid_speed"] for r in rows),
                         late_speed=fmean(r["late_speed"] for r in rows),pitch_rms=fmean(r["pitch_rms"] for r in rows),
                         commands=sum(r["commands"] for r in rows),scoring_seconds=scored["seconds"],
                         sha256=scored["sha256"]))
            save(out/f"{panel}.json",ledger)
            write_csv(out/f"{panel}.csv",saved)
    save(out/"complete.json",dict(fits=fits,common=common,seconds=monotonic()-clock,finished=stamp()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind",choices=("position","switch"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--cutoff",type=float,required=True)
    args = parser.parse_args()
    run(args.kind,args.workers,args.cutoff)


if __name__ == "__main__":
    main()
