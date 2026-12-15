"""Presentation starts only. Log every Euler substep and replay with Race.step."""
import numpy as np
import mujoco as mj
from arena import Race
from settings import LEVELS

def capture(seed, policy, tape, second=None, at=0):
    levels,geometry=LEVELS,True
    e = Race(strength=levels)
    e.reset(seed=seed, options={"tape": tape})
    m, d = e.model, e.data
    assert m.opt.timestep == 0.01 and m.opt.integrator == 0
    feet = [m.geom(n).id for n in ["bfoot", "ffoot"]]
    floor = m.geom("floor").id
    q = np.empty((1281, 18))
    points = []
    commands = []
    events = np.zeros((1281, 3), bool)
    hits = np.full((1281, 2), np.nan)
    slip = hits.copy()
    center = hits.copy()
    motors = np.empty((1280, 4))
    jac = np.empty((3, m.nv))
    for t in range(1281):
        if t % 5 == 0 and t < 1280:
            e.t = t // 5
            e.world(tape[e.t])
            source=second if second is not None and e.t>=at else policy
            u = source(e.obs())
            commands.append(u.copy())
            d.ctrl[:] = u * e.mult
        q[t, :9] = d.qpos
        q[t, 9:] = d.qvel
        # MuJoCo Euler leaves position-derived fields at the beginning of the step.
        if t < 1280:
            mj.mj_step(m, d)
            motors[t] = [
                np.mean(abs(u[e.power])),
                np.mean(abs(d.ctrl[e.power])),
                np.mean(abs(d.qfrc_actuator[3:6])),
                e.mult[e.power[0]],
            ]
            assert abs(motors[t, 0] * motors[t, 3] - motors[t, 1]) < 1e-6
        else:
            mj.mj_forward(m, d)
        if geometry:
            p = d.geom_xpos[1:, [0, 2]] - [e.x0, 0]
            axis = d.geom_xmat[1:, [2, 8]] * m.geom_size[1:, 1, None]
            points.append(np.stack([p - axis, p + axis], axis=1))
        for ct in d.contact:
            if floor not in ct.geom:
                continue
            foot = int(ct.geom.sum() - floor)
            if foot not in feet:
                events[t, 2] = True
                continue
            j = feet.index(foot)
            if events[t, j]:
                continue
            events[t, j] = True
            hits[t, j] = ct.pos[0] - e.x0
            mj.mj_jac(m, d, jac, None, ct.pos, int(m.geom_bodyid[foot]))
            slip[t, j] = jac[0] @ q[t, 9:]
            mj.mj_jacGeom(m, d, jac, None, foot)
            center[t, j] = jac[0] @ q[t, 9:]
    # A separate environment advances in groups of five as in ordinary evaluation.
    ref=Race(strength=levels)
    o,_=ref.reset(seed=seed,options={"tape":tape})
    for tick in range(256):
        source=second if second is not None and tick>=at else policy
        u=source(o)
        np.testing.assert_array_equal(u,commands[tick])
        o,r,done,_,_=ref.step(u)
        np.testing.assert_array_equal(q[5*(tick+1)],np.r_[ref.data.qpos,ref.data.qvel])
    assert done and ref.last[2]==q[-1,0]-e.x0
    e.close()
    ref.close()
    return dict(
        q=q,raw_controls=np.stack(commands),
        x=q[:, 0] - e.x0,
        z=q[:, 1] + 0.7,
        v=q[:, 9],
        contact=events,
        hits=hits,
        slip=slip,
        center=center,
        motors=motors,
        pose=np.array(points),
        world=tape.repeat(5),
    )


def flight(mask):
    return np.diff(np.flatnonzero(np.r_[True, ~mask, True])).max() - 1


def metrics(r, a, b):
    sl = slice(a, b)
    v = r["v"]
    c = r["contact"][sl]
    off = ~c.any(axis=1)

    def median(x):
        y = abs(r[x][sl])
        return np.nanmedian(y) if np.isfinite(y).any() else np.nan

    dx = r["x"][b] - r["x"][a]
    rear = r["motors"][sl].mean(0)
    strikes = np.sum(c[:, :2] & ~r["contact"][a - 1 : b - 1, :2])
    return dict(
        t0=a / 100,
        t1=b / 100,
        metres=dx,
        speed=100 * dx / (b - a),
        accel=(v[b] - v[a]) * 100 / (b - a),
        mean_abs_accel=100 * np.mean(abs(np.diff(v[a : b + 1]))),
        peak_height=r["z"][sl].max(),
        air_s=off.sum() / 100,
        longest_air_s=flight(off) / 100,
        ground_s=(~off).sum() / 100,
        foot_strikes=strikes,
        body_contact_s=c[:, 2].sum() / 100,
        slip_mps=median("slip"),
        center_mps=median("center"),
        slip_path_m=np.nansum(abs(r["slip"][sl])) / 100,
        rear_request=rear[0],
        rear_delivered=rear[1],
        rear_torque_Nm=rear[2],
        rear_multiplier=rear[3],
        inverted_s=(np.cos(r["q"][sl, 2]) < 0).sum() / 100,
        finish_m=r["x"][-1],
    )


