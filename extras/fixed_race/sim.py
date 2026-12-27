"""Fixed-distance scoring with native action cadence and course geometry."""
from dataclasses import asdict
from hashlib import sha256
from unittest.mock import patch
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from athlete_audit.handoff import handoff
from athlete_audit.benchmark import contestant, geometry_hash, reader
from athlete_audit.cat_falls import FloorReader, PRIMARY_LOAD_FRACTION
from clinic import visitors
from hpo.score import controller
from overnight.control import TimingLane
from refinement.residual import CorrectionLane
from tier1.lane import Lane
from tier1.obstacles import CatTrack, Track, card
from sprint80.race import adjudicate as cat_verdict
from running import Run
from measure import judge, sample_bars
from academy.exam import adjudicate as biped_verdict
from .courses import current, HURDLE_LINE, NATIVE_CAP, sections


def load(record):
    if "weights" not in record:
        return contestant(record)
    from tier1.common import sha
    assert sha(record["weights"]) == record["checksum"]
    return controller(record["weights"],record["activation"])


def timeout_reason(trace, stride):
    return "progressing_timeout" if trace[-1] - trace[max(0,len(trace)-1-stride)] >= .25 else "stalled_timeout"


def contact_onset(tick, streak):
    # Contacts from the Euler step ending at tick describe pose tick - 1.
    if not 0 < streak <= tick:
        raise ValueError((tick,streak))
    return tick-streak


def cat_events(e):
    overlap = min((t for _,t in e.samples[3] if t <= e.stop), default=None)
    detect = min((t+1 for _,t in e.contacts if t+1 <= e.stop), default=None)
    return dict(overlap_tick=overlap, detection_tick=detect,
                stop_tick=e.stop, adjudication_tick=e.stop, fall_tick=e.fall)


def cat_contact(detector, data, before, pitch):
    detector.sample(data,before,pitch)
    _,_,pitch,foot,limb,trunk = detector.rows.pop()
    return trunk >= PRIMARY_LOAD_FRACTION or (
        np.cos(pitch)<0 and foot+limb+trunk >= PRIMARY_LOAD_FRACTION)


def run(record, act, key, template, line, cap, retain_trace=False):
    body = record["body"]
    residual = record.get("residual")
    if record["group"]=="post-tier1-earth":
        from refinement.evaluation import records
        parent=records(("length/usual0/4096",))["length/usual0/4096"]
        lane=CorrectionLane(parent,parent["name"],arm="direct")
        residual=True
    else:
        lane = TimingLane(record["parent"],"Switch") if residual else Lane(body)
    course = sections(template,line)
    t = 0
    try:
        lane.reset(options={"key":key,"tape":np.zeros(lane.n,dtype=np.int8)})
        model,data = lane.model,lane.data
        physics = geometry_hash(lane)
        start = sha256(lane.initial.tobytes()).hexdigest()
        sense,_ = reader(record,lane,20,running=True) if not residual else (lane.obs,None)
        detector = FloorReader(model) if lane.cat else None
        dt = model.opt.timestep
        active = -2
        trace = [0.]
        poses = [data.qpos.copy()] if retain_trace else None
        streak = 0
        onset_tick = None
        entries = []
        exposure = [0]*len(course)
        furthest = 0.
        recovery = []

        def world(index):
            nonlocal active
            if active == index:
                return
            if active >= 0:
                recovery.append((len(trace)-1,active,trace[-1]))
            active = index
            lane.w = course[index].law if index >= 0 else 0
            strength = course[index].strength if index >= 0 else 1.
            model.opt.gravity[2] = lane.gravity*(strength if lane.w==1 else 1.)
            model.geom_friction[:,0] = lane.friction*(strength if lane.w==2 else 1.)
            lane.drive[3,:] = 1.
            lane.drive[3,:3 if lane.cat else 0] = strength if lane.w==3 else 1.
            if not lane.cat:
                lane.drive[3,3:] = strength if lane.w==3 else 1.
            if index >= 0:
                lane.gauges[lane.w,lane.w-1] = strength-1
                entries.append((len(trace)-1,index,trace[-1]))

        result = None
        fallen = False
        for tick in range(1,round(cap/dt)+1):
            world(current(course,lane.x))
            if (tick-1)%lane.skip == 0:
                t = (tick-1)//lane.skip
                lane.t = min(t,lane.n)
                action = np.asarray(act(sense())).clip(-1,1)
                if residual:
                    allowed = lane.variant!="gated" or lane.w or t < lane.last_disturbance+2*lane.hz+1
                    action = lane.adjust(action) if allowed else lane.nominal
                    if lane.w:
                        lane.last_disturbance = t
                    lane.previous[:] = lane.drive[lane.w]*action
            data.ctrl[:] = lane.drive[lane.w]*action
            before,pitch = float(data.qpos[0]),float(data.qpos[2])
            mj.mj_step(model,data)
            if active >= 0:
                exposure[active] += 1
            x=lane.x
            trace.append(x)
            if poses is not None:
                poses.append(data.qpos.copy())
            furthest=max(furthest,x)
            if detector:
                contact = cat_contact(detector,data,before,pitch)
                streak = streak+1 if contact else 0
                fallen = streak >= round(.1/dt)
            else:
                fallen = not (.8 < data.qpos[1] < 2. and abs(data.qpos[2]) < 1.)
            if fallen:
                onset_tick = contact_onset(tick,streak) if detector else tick
                result = "fall"
                break
            if x >= line:
                assert all(exposure), "A finish skipped a disturbance section"
                result = "finish"
                break
        if result is None:
            result = timeout_reason(trace,round(2/dt))
        end = tick if onset_tick is None else onset_tick
        row = dict(key=key,physics=physics,start=start,distance=line,finish=result=="finish",
                   time=tick*dt if result=="finish" else None, elapsed=tick*dt,
                   metres=line if result=="finish" else max(0.,trace[end]), peak=min(line,furthest),
                   failure=None if result=="finish" else result,fall_onset=onset_tick,fall_confirmation=tick if fallen else None,
                   pending_cat_contact=bool(streak and result=="finish"),commands=t+1,
                   dt=dt, sections=[asdict(s) for s in course],entries=entries,
                   exposure=[n*dt for n in exposure],
                   recovery=[(i,trace[min(len(trace)-1,k+round(2/dt))]-x,
                              k+round(2/dt)<len(trace)) for k,i,x in recovery])
        if retain_trace:
            row["trajectory_x"]=trace
            row["qpos"]=np.asarray(poses).tolist()
        return row
    finally:
        lane.close()


class LongCatTrack(CatTrack):
    def start(self, key, heights, readings=None, old=False, positions=None, ghost=False):
        self.positions = list(positions)
        self.heights, self.readings, self.old = heights, readings, old
        self.line = self.fall = None
        self.stop = 0
        obs,_ = Run.reset(self,options=dict(key=key,ghost=ghost))
        self.trace[0] = self.data.qpos
        return obs


def long_verdict(track, physical_limit, substeps):
    """Apply the established clearance tests to every bar, including the second half."""
    e=track.e
    if track.cat:
        trace=e.trace[:e.stop+1]
        e.contacts=[(i,t) for i,t in e.contacts if t<=e.stop]
        e.passages=[(i,t) for i,t in e.passages if t<=e.stop]
        e.samples=sample_bars(e,trace)
        details=judge(e,trace,*e.samples)
        r=cat_verdict(details,e.line,e.fall,cutoff=physical_limit*substeps)
        return dict(legal=r["time"] is not None,prefix=r["jumps"],time=None if r["time"] is None else r["time"]*.01,
                    stop=e.stop,metres=float(trace[-1,0]-e.x0),start=track.initial,fall=e.fall is not None,
                    hit=any(b["hit"]>=0 for b in details),timeout=r["reason"]=="timeout",commands=e.t)
    r,_=biped_verdict(e)
    return dict(legal=r["success"],prefix=r["prefix"],time=None if r["finish"] is None else r["finish"]*.002,
                stop=r["stop"],metres=r["metres"],start=track.initial,fall=r["fall"]>=0,
                hit=r["hit"]>=0,timeout=r["status"]=="timeout",commands=e.t)


def jump(record,act,key,layout,cap,retain_trace=False,*,line=None,native_sensors=False,diagnostics=False):
    body=record["body"]
    cat=body=="cat"
    native=NATIVE_CAP["hurdles",body]
    cfg=card("vault" if cat else "spring")["cfg"]
    line=HURDLE_LINE[body] if line is None else line
    extended=line>HURDLE_LINE[body]
    track=Track(body,cfg)
    if cat and extended:
        track.e=LongCatTrack(cfg)
    # Cat reset normally builds an exhibition layout before replacing it with
    # explicit bars. Supply the registered layout directly for research seeds.
    if cat:
        physical_seed=int(np.random.SeedSequence([20261214,28,key]).generate_state(1)[0])
        with patch("running.course",return_value=tuple((x,h/100) for x,h in layout)), \
             patch("running.create",return_value=SimpleNamespace(seed=physical_seed)):
            track.begin(key,layout)
    else:
        track.begin(key,layout)
    e=track.e
    if not cat:
        e.line=line
    dt=e.model.opt.timestep
    substeps=5 if cat else 4
    physical_limit=round(cap/(dt*substeps))
    clock_limit=round(native/(dt*substeps))
    trace=np.empty((physical_limit*substeps+1,9))
    trace[0]=e.trace[0]
    e.trace=trace
    detector=FloorReader(e.model) if cat else None
    streak=0
    if cat:
        def tap(env,tick):
            nonlocal streak
            if e.stop:
                return
            q=e.data.qpos
            e.trace[tick]=q
            previous=e.trace[tick-1]
            streak=streak+1 if cat_contact(detector,e.data,previous[0],previous[2]) else 0
            if abs(q[2])>=1.35 or streak>=round(.1/dt):
                e.fall=tick
            if e.x>=line:
                e.line=tick
            if e.fall or e.line or e.hits or tick==physical_limit*substeps:
                e.stop=tick
        e.tap=tap
        e.stop_at_tap=True
    physics=geometry_hash(e)
    sense,sensor=reader(record,e,native,running=False)
    while not e.stop:
        original=e.t
        e.t=min(original,clock_limit)
        e.limit=clock_limit
        u=act(sense())
        e.t=original
        e.limit=physical_limit
        if cat:
            e.step(u)
        elif sensor is not None and sensor.track:
            visitors.move(e,sensor,u)
        else:
            e.advance(u)
        if native_sensors and not cat:
            handoff(e,record["view"])
    verdict=long_verdict(track,physical_limit,substeps) if extended else track.verdict()
    finish=bool(verdict["legal"])
    xs=e.trace[:verdict["stop"]+1,0]-e.trace[0,0]
    reason=None if finish else ("contact" if verdict["hit"] else "fall" if verdict["fall"] else
               timeout_reason(xs,round(2/dt)) if verdict["timeout"] else "missed_clearance")
    row=dict(key=key,physics=physics,start=verdict["start"],distance=line,
             finish=finish, time=verdict["time"],elapsed=verdict["stop"]*dt,
             metres=verdict["metres"],peak=float(max(xs)),failure=reason,layout=layout,
             dt=dt, prefix=verdict["prefix"],commands=verdict["commands"])
    if cat:
        row.update(cat_events(e))
    if diagnostics and not cat:
        grade,bars=biped_verdict(e)
        assert grade["prefix"]==row["prefix"] and bool(grade["success"])==finish
        poses=e.trace[:grade["stop"]+1]
        row.update(hit_tick=grade["hit"],fall_tick=grade["fall"],bars=[])
        for b in bars:
            mark=b["x"]
            approach=np.flatnonzero(poses[:,0]>=mark-1.5)
            before=None
            if len(approach) and approach[0]>=20:
                i=approach[0]
                vx,vz=(poses[i,:2]-poses[i-20,:2])/(20*dt)
                before=dict(vx=vx,vz=vz,pitch=poses[i,2])
            row["bars"].append(dict(bar=b["bar"],approach=before,hit=int(b["hit"]),
                jump=bool(b["jump"]),margin=b["margin"] if b["margin"] is not None and np.isfinite(b["margin"]) else None,
                takeoff=mark-poses[b["off"],0] if b["off"]>=0 else None,
                landing=poses[b["land"],0]-mark if b["land"]>=0 else None))
    if retain_trace:
        row["trajectory_x"]=xs.tolist()
        row["qpos"]=e.trace[:verdict["stop"]+1].tolist()
    return row
