"""Score Cat support at MuJoCo substeps without changing any locked evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import cos
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from athlete_audit.benchmark import Lane, card, contestant, geometry_hash, ordinary, put, read, reader, Track
from tier1.lane import schedule

ENTRIES = (2, 13, 17, 49, 50, 51, 52, 329)
EVENTS = ("earth", "moon", "ice", "leg", "to_ice", "moon_ice")
HURDLERS = (2, 329)
PANELS = ("ordinary", "both")
PRIMARY_LOAD_FRACTION = .10
MIN_JUMP_S = .08
DURATIONS = (.05, .10, .20)
FORCES = (.05, .10, .20)
STATES = ("foot_supported", "other_limb_support", "flight", "trunk_support", "inverted_support", "light_trunk_contact")
FOOT, LIMB, FLY, TRUNK, INVERTED, LIGHT_CONTACT = range(len(STATES))
EPS = 1e-6


class FloorReader:
    """Read solved floor loads only. Never call forward on integration data."""

    def __init__(self, model):
        self.model = model
        self.floor = model.geom("floor").id
        self.feet = {model.geom(n).id for n in ("bfoot", "ffoot")}
        self.trunk = {model.geom(n).id for n in ("torso", "head")}
        self.mass = float(model.body_mass.sum())
        self.force = np.zeros(6)
        self.rows = []

    def sample(self, data, before, pitch):
        loads = [0., 0., 0.]
        for i in range(data.ncon):
            pair = data.contact[i].geom
            if self.floor not in pair or data.contact[i].efc_address < 0:
                continue
            body = int(pair[1] if pair[0] == self.floor else pair[0])
            mj.mj_contactForce(self.model, data, i, self.force)
            # The floor has a vertical contact normal in these planar models.
            assert abs(abs(data.contact[i].frame[2]) - 1.) < 1e-10
            group = 0 if body in self.feet else 2 if body in self.trunk else 1
            loads[group] += max(0., self.force[0])
        weight = self.mass * abs(float(self.model.opt.gravity[2]))
        self.rows.append((before, float(data.qpos[0]), pitch, *(x/weight for x in loads)))


def states(samples, fraction):
    _, _, pitch, foot, limb, trunk = np.asarray(samples).T
    inverted = np.cos(pitch) < 0
    labels = np.full(len(pitch), FLY)
    labels[trunk > EPS] = LIGHT_CONTACT
    labels[foot+limb > EPS] = LIMB
    labels[foot > EPS] = FOOT
    labels[trunk >= fraction] = TRUNK
    labels[inverted & (foot+limb+trunk >= fraction)] = INVERTED
    return labels


def fall(labels, ticks):
    streak = 0
    for i, s in enumerate(labels):
        streak = streak+1 if s in (TRUNK, INVERTED) else 0
        if streak == ticks:
            return i+1-ticks, i+1
    return None, None


def summarize(samples, dt, origin):
    q = np.asarray(samples)
    assert len(q) and np.isfinite(q).all()
    labels = states(q, PRIMARY_LOAD_FRACTION)
    sensitivity = {}
    for force in FORCES:
        for dwell in DURATIONS:
            if force != PRIMARY_LOAD_FRACTION and dwell != .10:
                continue
            start, confirmed = fall(states(q, force), round(dwell/dt))
            sensitivity[f"{force:.2f}/{dwell:.2f}"] = dict(
                onset_s=None if start is None else start*dt,
                confirmed_s=None if confirmed is None else confirmed*dt,
                metres=float(q[-1, 1] if start is None else q[start, 0])-origin)
    start, confirmed = fall(labels, round(.10/dt))
    clean_flight = (q[:, 3:].sum(axis=1) <= EPS)
    boundaries = np.flatnonzero(np.diff(np.r_[False, clean_flight, False])).reshape(-1, 2)
    # Foot-to-foot unsupported flight before the first confirmed failure.
    jumps = sum(0 < lo < hi < (len(q) if start is None else start)
                and (hi-lo)*dt >= MIN_JUMP_S-1e-9
                and labels[lo-1] == labels[hi] == FOOT
                and cos(q[lo-1, 2]) >= 0 and cos(q[hi, 2]) >= 0
                and q[[lo-1, hi], 5].max() <= EPS
                for lo, hi in boundaries)
    onset_kind = STATES[labels[start]] if start is not None else None
    return dict(sensitivity=sensitivity, primary=sensitivity["0.10/0.10"],
                fall_onset_kind=onset_kind, ticks=len(q), jumps=int(jumps),
                seconds_by_state={name:float((labels==j).sum()*dt) for j,name in enumerate(STATES)},
                inverted_air_s=float((clean_flight & (np.cos(q[:,2])<0)).sum()*dt),
                inverted_supported_m=float((q[:,1]-q[:,0])[labels==INVERTED].sum()))


def running(r, act, key, event):
    e = Lane("cat")
    tape,_,_ = schedule("cat", key, event)
    e.reset(options={"key":key,"tape":tape})
    stamp = geometry_hash(e)
    sense,_ = reader(r,e,20,running=True)
    model,data=e.model,e.data
    detector=FloorReader(model)
    trace=[0.]
    try:
        for t, law in enumerate(tape):
            if e.w != law:
                e.world(law)
            e.t=t
            data.ctrl[:] = e.drive[law]*act(sense())
            for _ in range(e.skip):
                before,pitch = float(data.qpos[0]),float(data.qpos[2])
                mj.mj_step(model,data)
                detector.sample(data,before,pitch)
            trace.append(e.x)
        result={"physics":stamp,"trace":sha256(np.array(trace).tobytes()).hexdigest(),
                "start":sha256(e.initial.tobytes()).hexdigest(),"metres":trace[-1]}
        out=summarize(detector.rows,model.opt.timestep,e.x0)
        return result,out,detector.rows
    finally:
        e.close()


def hurdles(r, act, key, panel):
    t=Track("cat",card("vault")["cfg"])
    t.begin(key,ordinary("cat",key,panel))
    e=t.e
    sense,_=reader(r,e,30,running=False)
    detector=FloorReader(e.model)
    stamp=geometry_hash(e)
    record=e.tap

    def tap(env, tick):
        if not env.stop:
            before=env.trace[tick-1]
            detector.sample(env.data,float(before[0]),float(before[2]))
        record(env,tick)

    e.tap=tap
    try:
        while not e.stop:
            e.step(act(sense()))
        result={**t.verdict(), "physics":stamp}
        out=summarize(detector.rows,e.model.opt.timestep,e.x0)
        # Preserve the existing hurdle judge. Supplemental cuts can exclude a
        # previously legal finish, but cannot certify a run stopped by the old judge.
        out["legal_and_no_support_fall"]=int(result["legal"] and out["primary"]["onset_s"] is None)
        return result,out,detector.rows
    finally:
        e.close()


def run_case(job):
    index,row,event,keys,sport,original=job
    act=contestant(row)
    output, signals=[], {}
    for key in keys:
        result, judged, raw=(running if sport=="running" else hurdles)(row,act,key,event)
        reference=original[key]
        for field in ("physics","trace","start","metres"):
            assert result[field]==reference[field], (index,key,event,field,result[field],reference[field])
        output.append(dict(id=index,name=row["name"],actor=row["checksum"],key=key,sport=sport,
                           event=event,original=result,fall_aware=judged))
        signals[str(key)]=np.asarray(raw)
    return index,event,output,signals


def run(audit, output, workers):
    registry=read(audit/"confirmation.json")
    keys=tuple(read(audit/"registration.json")["confirm"][:12])
    assert all(i in registry["entries"] and registry["records"][i]["body"]=="cat" for i in ENTRIES)
    jobs=[]
    inputs={}
    for i in ENTRIES:
        path=audit/"confirm"/f"{i:04}.json"
        inputs[str(path.relative_to(audit))]=sha256(path.read_bytes()).hexdigest()
        old=read(path)["rows"]
        for sport,events in (("running",EVENTS),("hurdles",PANELS if i in HURDLERS else ())):
            for event in events:
                selected={q["key"]:q for q in old if q["event"]==event and q["key"] in keys}
                assert set(selected)==set(keys)
                jobs.append((i,registry["records"][i],event,keys,sport,selected))
    output.mkdir(exist_ok=False)
    code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    put(output/"design.json",dict(revision=code,keys=keys,entrants=ENTRIES,events=EVENTS,panels=PANELS,
                                 hurdles=HURDLERS,gravity_normal_load_fraction=PRIMARY_LOAD_FRACTION,
                                 dwell_s=.10,existing_receipts=inputs,
                                 signal_columns=["x_before","x_after","pitch_before","foot","limb","trunk"]))
    with ProcessPoolExecutor(workers) as pool:
        for i,event,scores,signal in pool.map(run_case,jobs):
            put(output/f"{i}-{event}.json",scores)
            with (output/f"{i}-{event}.npz").open("xb") as f:
                np.savez_compressed(f, **signal)
    print("Verified original trace and matched physics for",len(jobs)*len(keys),"pilot races")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    run(a.audit,a.output,a.workers)
