"""Registered rank-0 diagnostics. Deterministic development inference only."""
from collections import deque
from hashlib import sha256
import subprocess
from time import monotonic

import mujoco as mj
import numpy as np

from archive_store import artifacts, workspace
from athlete_audit.benchmark import contestant, geometry_hash, reader
from clinic import visitors
from tier1.common import read, save, stamp
from tier1.lane import Lane, schedule
from tier1.obstacles import PANEL, Track, card, ordinary
from tier1.sprint import SINGLE, heat

COACHES = ("Switch", "Flux", "Leap")
HURDLERS = ("Spring", "horizon/wide/1536")
CALIBRATION = range(98461000, 98461004)
ASSESSMENT = range(98462000, 98462008)
CAP = 750_000
MASK = mj.mjtState.mjSTATE_INTEGRATION


def digest(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def state(e):
    values = np.empty(mj.mj_stateSize(e.model, MASK))
    mj.mj_getState(e.model, e.data, values, MASK)
    return values


def registry():
    source = workspace()/"artifacts/athlete-audit-v1/registration.json"
    records = {}
    for row in read(source)["records"]:
        for ref in [row, *row["aliases"]]:
            name = ref["name"]
            if name in (*COACHES, *HURDLERS):
                assert name not in records
                records[name] = row
    assert set(records) == {*COACHES, *HURDLERS}
    return records


def contact(e):
    model, data = e.model, e.data
    floor = model.geom("floor").id
    feet = (model.geom("foot_geom").id, model.geom("foot_left_geom").id)
    loads = np.zeros(2)
    support = np.zeros(2, dtype=bool)
    force = np.empty(6)
    for i in range(data.ncon):
        a, b = data.contact[i].geom
        other = b if a == floor else a if b == floor else None
        if other in feet:
            j = feet.index(other)
            mj.mj_contactForce(model, data, i, force)
            support[j] = True
            loads[j] += max(0., force[0])
    return loads, support


def run_segment(e, sense, act, end):
    rows = []
    traces = sha256()
    while e.t < end and not e.fallen:
        obs = sense()
        u = act(obs)
        traces.update(obs.tobytes()+u.tobytes())
        law = e.w
        applied = u*e.drive[law]
        loads, support = contact(e)
        before = e.x
        tick = e.t
        e.step(u)
        traces.update(state(e).tobytes())
        rows.append((tick, law, e.x-before, abs(u)>=1, abs(applied), loads, support,
                     abs(e.data.actuator_force.copy())))
    return rows, traces.hexdigest()


def section(samples, start, end):
    rows = [r for r in samples if start <= r[0] < end]
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), progress=sum(r[2] for r in rows),
                mean_speed_mps=float(np.mean([r[2] for r in rows])*125),
                saturation=np.mean([r[3] for r in rows], axis=0).tolist(),
                delivered=np.mean([r[4] for r in rows], axis=0).tolist(),
                normal_force=np.mean([r[5] for r in rows], axis=0).tolist(),
                foot_contact=np.mean([r[6] for r in rows], axis=0).tolist(),
                actuator_force=np.mean([r[7] for r in rows], axis=0).tolist())


def heat_branch(key, event, panel, records, actions, verify):
    tape, a, b = schedule("biped", key, event)
    earth = np.zeros_like(tape)
    donor = Lane("biped")
    donor.reset(options=dict(tape=earth, key=key))
    earth_physics = geometry_hash(donor)
    sense, _ = reader(records["Switch"], donor, 20, running=True)
    prefix, prefix_hash = run_segment(donor, sense, actions["Switch"], a)
    initial = digest(donor.initial)
    if verify:
        baseline = Lane("biped")
        def official_action(_):
            return actions["Switch"](official_action.sense())
        baseline.reset(options=dict(tape=earth, key=key))
        official_action.sense = reader(records["Switch"], baseline, 20, running=True)[0]
        official = heat(baseline, official_action, key, "earth")
        baseline.close()
    else:
        official = None
    entry = dict(key=key, event=event, panel=panel, onset=a/125, restore=b/125,
                 earth_start=initial, earth_physics=earth_physics, prefix=prefix_hash,
                 prefix_commands=donor.t, prefix_metres=donor.x, reached=not donor.fallen,
                 before=section(prefix, a-250, a), branches=[])
    commands = donor.t + (official["commands"] if official else 0)
    if donor.fallen:
        if official:
            assert official["commands"] == donor.t and official["metres"] == donor.x
        donor.close()
        return entry, None, commands

    start = state(donor)
    receipt = dict(state=start.tolist(), state_sha256=digest(start), clock=donor.t,
                   x0=donor.x0, switch_input=sense().tolist(), tape=tape.tolist(),
                   entry=entry["key"], event=event, model_before=earth_physics)
    donor.close()

    for mode, plan in (("earth", earth), ("changed", tape)):
        for name, record in records.items():
            e = Lane("biped")
            e.reset(options=dict(tape=plan, key=key))
            assert digest(e.initial)==initial and geometry_hash(e)==earth_physics
            observe, _ = reader(record, e, 20, running=True)
            e.t = a
            e.world(plan[a])
            mj.mj_setState(e.model, e.data, start, MASK)
            mj.mj_forward(e.model, e.data)
            mj.mj_setState(e.model, e.data, start, MASK)
            np.testing.assert_array_equal(state(e), start)
            boundary_physics = geometry_hash(e)
            before = observe().copy()
            progress = e.x
            rows = []
            cuts = {}
            for end in (a+250, b, b+250, e.n):
                chunk, check = run_segment(e, observe, actions[name], end)
                cuts[end] = dict(x=e.x, stamp=check, reached=int(e.t==end))
                rows.extend(chunk)
            assert all(r[1]==plan[r[0]] for r in rows)
            if verify:
                direct = Lane("biped")
                direct.reset(options=dict(tape=plan, key=key))
                native_donor = reader(records["Switch"], direct, 20, running=True)[0]
                native_other = reader(record, direct, 20, running=True)[0]
                _, direct_prefix = run_segment(direct, native_donor, actions["Switch"], a)
                assert direct.t == a and direct_prefix == prefix_hash
                np.testing.assert_array_equal(state(direct), start)
                np.testing.assert_array_equal(native_other(), before)
                for end in cuts:
                    _, trace = run_segment(direct, native_other, actions[name], end)
                    assert trace == cuts[end]["stamp"] and direct.x == cuts[end]["x"]
                commands += direct.t
                np.testing.assert_array_equal(state(e), state(direct))
                direct.close()
                if mode=="earth" and name=="Switch":
                    assert (e.x,e.t,int(not e.fallen)) == (official["metres"],
                                                           official["commands"],official["survive"])
            entry["branches"].append(dict(name=name,mode=mode,input=digest(before),
                                          physics=boundary_physics,
                                          survived=int(not e.fallen),metres=e.x,stop=e.t,
                                          exposure=int(e.t>a),restored=int(e.t>b),
                                          response=cuts[a+250]["x"]-progress,
                                          recovery=cuts[b+250]["x"]-cuts[b]["x"],
                                          cuts=cuts, first=section(rows,a,a+250),
                                          during=section(rows,a,b),
                                          after=section(rows,b,b+250),verified=verify))
            commands += len(rows)
            e.close()
    return entry, receipt, commands


def hurdle_proxy(env, sensor, detail, states):
    """Reconstruct the identifiable passage and survival terms on common-judge traces."""
    source = sensor.cfg
    passes = dict(sensor.passages)
    hits = {}
    for j, tick in env.contacts:
        hits.setdefault(j, tick)
    bonus = float(source.get("bonus", 0.))
    beyond = float(source.get("beyond", 0.))
    delay = round(.28/env.dt)
    events = []
    pending = deque()
    paid = set()
    cleared = set()
    for t, snapshot in enumerate(states, start=1):
        begin, end = (t-1)*4, t*4
        for j in passes:
            if j in cleared or not begin < passes[j] <= end:
                continue
            cleared.add(j)
            if hits.get(j, end+1) <= end:
                continue
            if bonus:
                events.append(dict(bar=j,at=t,term="clean",value=bonus))
                paid.add(j)
            if beyond:
                pending.append((j, t+delay))
        for j in sorted(paid.copy()):
            if hits.get(j,end+1) <= end:
                events.append(dict(bar=j,at=t,term="clean_revoked",value=-bonus))
                paid.remove(j)
        if pending and pending[0][1]<=t:
            j,_ = pending.popleft()
            q = snapshot[:3]
            upright = .8 < q[1] < 2. and -1. < q[2] < 1.
            if upright and hits.get(j,end+1)>end and q[0]>=env.bars[j][0]+.5:
                events.append(dict(bar=j,at=t,term="beyond",value=beyond))
    for event in events:
        event["judged_jump"] = bool(detail[event["bar"]]["jump"])
    return events


def hurdle_diagnostic(name, record, action, key, panel):
    track = Track("biped", card("spring")["cfg"])
    track.begin(key, ordinary("biped", key, panel))
    env = track.e
    physical = geometry_hash(env)
    sense, sensor = reader(record, env, 12, running=False)
    states, receipts = [], []
    while not env.stop:
        obs = sense()
        u = action(obs)
        receipts.append((state(env),obs,u))
        visitors.move(env, sensor, u)
        states.append(env.data.qpos.copy())
    score = track.verdict(check=key==ASSESSMENT.start)
    bars = track.detail
    fail = next((j for j, bar in enumerate(bars) if not bar["jump"]), None)
    mark = None
    if fail is not None:
        bar = bars[fail]
        if bar["hit"] >= 0:
            phase = "approach/contact" if bar["off"]<0 or bar["hit"]<bar["off"] else "flight/contact"
            tick = bar["hit"]
        elif bar["passed"] < 0:
            phase = "failed before complete passage"
            tick = score["stop"]
        else:
            phase = "passage without judged flight" if bar["off"]<0 else "failed flight or landing check"
            tick = bar["check"] if bar["check"]>=0 else score["stop"]
        command = min(max(0, (int(tick)-1)//4),len(receipts)-1)
        q,obs,u = receipts[command]
        mark = dict(bar=fail,phase=phase,tick=tick,command=command,
                    before=q.tolist(),obs=obs.tolist(),action=u.tolist(),state_sha256=digest(q))
    return dict(name=name,key=key,panel=panel,physical=physical,
                **score,bars=bars,first_failure=mark,proxy=hurdle_proxy(env,sensor,bars,states))


def choose(rows, event):
    relevant = [r for r in rows if r["event"]==event and r["reached"]]
    scores = {}
    for name in COACHES[1:]:
        runs = [next(b for b in r["branches"] if b["name"]==name and b["mode"]=="changed")
                for r in relevant]
        scores[name] = (sum(b["survived"] for b in runs),sum(b["response"] for b in runs))
    return max(scores,key=scores.get) if relevant else "Switch"


def run():
    start = monotonic()
    out = artifacts("frozen-athlete-diagnostics-v1")
    out.mkdir()
    records = registry()
    actions = {k:contestant(v) for k,v in records.items()}
    save(out/"registration.json",dict(calibration=list(CALIBRATION), assessment=list(ASSESSMENT),
         hurdle_keys=list(ASSESSMENT), events=SINGLE, panels=PANEL, incumbent="Switch",
         eligible=records, deployment="deterministic", code=subprocess.check_output(
         ["git","rev-parse","HEAD"],text=True).strip(), command_cap=CAP, started=stamp(),
         choose="Calibration survivors, then two-second progress. Flux first on exact ties.",
         cuts="a, a+2, b, b+2, finish; terminal displacement carried forward.",
         estimate="For each law report all-start survival (including pre-exposure falls), "
                  "conditional rescue/harm, response and restoration distances. "
                  "Candidate-set hindsight uses survival then response.",
         hurdle_proxy="Reconstruct clean and beyond credits on common-judge path using "
                      "native sensor rear-edge passages and independent-contact records. "
                      "This is not a replay of native total training return."))
    running_records = {k:records[k] for k in COACHES}
    running_actions = {k:actions[k] for k in COACHES}
    rows, snapshots, used = [], [], 0
    for panel, keys in (("calibration",CALIBRATION),("diagnosis",ASSESSMENT)):
        for event in SINGLE:
            for key in keys:
                row, snapshot, commands = heat_branch(key,event,panel,running_records,running_actions,
                    verify=(key==keys.start or key==keys.start+1 and not rows[-1]["reached"]))
                rows.append(row)
                if snapshot is not None:
                    snapshots.append(snapshot)
                used += commands
        save(out/f"{panel}.json",[r for r in rows if r["panel"]==panel])
        if panel=="calibration":
            save(out/"fixed-recipients.json",{e:choose(rows,e) for e in SINGLE})
    assert used + len(HURDLERS)*len(PANEL)*len(ASSESSMENT)*1500 <= CAP
    hurdles = [hurdle_diagnostic(name,records[name],actions[name],key,panel)
               for key in ASSESSMENT for panel in PANEL for name in HURDLERS]
    for first,second in zip(hurdles[::2],hurdles[1::2],strict=True):
        assert first["physical"]==second["physical"] and first["start"]==second["start"]
    save(out/"snapshots.json",snapshots)
    save(out/"hurdles.json",hurdles)
    h = sum(r["commands"] for r in hurdles)
    save(out/"complete.json",dict(running=used,hurdles=h,commands=used+h,
                                  seconds=monotonic()-start,finished=stamp()))
    print(stamp(), "Diagnostics complete", out, flush=True)


if __name__=="__main__":
    run()
