"""One physical world. Only the observation reader and motor command differ."""

from functools import lru_cache
from hashlib import sha256
import io
import types

import mujoco as mj
import numpy as np
import torch
from torch.nn.functional import linear

from academy.environment import Lesson, layout, start_state
from academy.exam import adjudicate
from . import courses
from .files import SOURCE, read, deps
from .catalog import BANK, menu

deps()
from clinic import sight, visitors


# Make a private copy of the reset function's name bindings. The original
# module, functions, reset RNG and compiled collision tree are untouched.
def _layout(skill, key):
    return courses.bars("novel", key) if skill == "novel" else layout(skill, key)


base = Lesson.begin
begin = types.FunctionType(
    base.__code__,
    dict(base.__globals__, layout=_layout),
    base.__name__,
    base.__defaults__,
    base.__closure__,
)
begin.__kwdefaults__ = base.__kwdefaults__.copy()


def reset(panel, key):
    e = Lesson(record=True, version=2)
    begin(e, {"standard": "race", "shifted": "tour", "novel": "novel"}[panel], key)
    assert (e.t, e.limit, e.line, e.dt, e.model.opt.timestep) == (0, 1500, 24.0, 0.008, 0.002)
    assert e.bars == courses.bars(panel, key)
    q, v = start_state(key)
    assert np.array_equal(e.data.qpos, q) and np.array_equal(e.data.qvel, v)
    assert e.data.time == 0.0 and e.model.nu == 6 and e.model.nq == e.model.nv == 9
    return e


def checksum(*arrays):
    d = sha256()
    for a in arrays:
        a = np.asarray(a)
        d.update(f"{a.shape}:{a.dtype.str}/".encode())
        d.update(a.tobytes())
    return d.hexdigest()


@lru_cache(128)
def physical(m, bars):
    # Hash full MuJoCo binary and independently grouped physical fields.
    binary = np.empty(mj.mj_sizeModel(m), dtype=np.uint8)
    mj.mj_saveModel(m, None, binary)
    b = sha256(binary.tobytes()).hexdigest()
    gate_ids = []
    for j, (x, h) in enumerate(bars):
        g = m.geom(f"gate{j}")
        gate_ids.append(g.id)
        assert g.type[0] == mj.mjtGeom.mjGEOM_BOX and g.contype[0] == g.conaffinity[0] == 1
        assert np.array_equal(g.pos, [x, 0, h / 2]) and np.array_equal(g.size, [0.055, 0.35, h / 2])
        assert np.array_equal(g.friction, [0.4, 0.1, 0.1])
    assert gate_ids == [1, 2, 3]
    parts = []
    for prefix in ("body_", "jnt_", "dof_", "actuator_"):
        parts.extend(
            getattr(m, n)
            for n in sorted(dir(m))
            if n.startswith(prefix) and isinstance(getattr(m, n), np.ndarray)
        )
    # Body bounding-volume trees include the obstacles. Keep those in the
    # full fingerprint, use only invariant mechanical fields for this one.
    mechanical = checksum(
        m.body_mass,
        m.body_inertia,
        m.body_ipos,
        m.body_iquat,
        m.jnt_range,
        m.jnt_axis,
        m.jnt_pos,
        m.dof_armature,
        m.dof_damping,
        m.dof_frictionloss,
        m.actuator_gear,
        m.actuator_biasprm,
        m.actuator_gainprm,
        m.actuator_ctrlrange,
        m.actuator_ctrllimited,
        m.actuator_trnid,
        m.opt.timestep,
        m.opt.gravity,
        int(m.opt.integrator),
        int(m.opt.solver),
        int(m.opt.disableflags),
    )
    rules = checksum(
        m.geom_type,
        m.geom_contype,
        m.geom_conaffinity,
        m.geom_friction,
        m.geom_margin,
        m.geom_gap,
        m.geom_solref,
        m.geom_solimp,
        m.geom_condim,
        m.geom_size[4:],
        m.geom_quat[4:],
    )
    return b, mechanical, rules, checksum(*parts)


def witness(e):
    state = mj.mjtState.mjSTATE_INTEGRATION
    v = np.empty(mj.mj_stateSize(e.model, state), np.float64)
    mj.mj_getState(e.model, e.data, v, state)
    full, body, contacts, structure = physical(e.model, e.bars)
    return dict(
        model=full,
        mechanics=body,
        collisions=contacts,
        structure=structure,
        initial=checksum(v),
        qv=checksum(e.data.qpos, e.data.qvel),
    )


@lru_cache(32)
def load_controller(uid, spec):
    if spec.startswith("program:"):
        _, name, j = spec.split(":")
        ot, listing, pool = menu()
        assert (name, int(j)) in listing or (name, "") in listing

        def compound(x, draw=None):
            assert draw is None
            return ot.choose(x, name, int(j), pool)

        return compound
    buf = (BANK / f"{uid}.npz").read_bytes()
    assert sha256(spec.encode() + buf).hexdigest() == uid
    with np.load(io.BytesIO(buf), allow_pickle=False) as f:
        w = [torch.from_numpy(f[f"arr_{i}"]) for i in range(len(f.files))]
    assert len(w) in (6, 7)
    scale = w[-1].exp() if len(w) == 7 else None
    fork = spec.startswith("clinic:")
    # Snapshot forked products are the original deployment convention.
    if fork:
        left, right = w[0][:, :64].contiguous(), w[0][:, 64:].contiguous()

    def predict(x, draw=None):
        y = torch.from_numpy(x)[None]
        if fork:
            v = linear(y[:, :64].contiguous(), left, w[1]) + linear(y[:, 64:].contiguous(), right)
        else:
            v = linear(y, w[0], w[1])
        y = linear(linear(v.tanh(), w[2], w[3]).tanh(), w[4], w[5])[0]
        if draw is not None:
            assert scale is not None
            y = y + torch.from_numpy(draw) * scale
        return y.clamp(-1, 1).numpy()

    return predict


@lru_cache(8)
def config(lab):
    return read(SOURCE / lab / "config.json")["cfg"]


def advance_gate(e):
    if e.next < len(e.bars) and e.x > e.bars[e.next][0]:
        e.geometry()
        d, i = e.view, e.ids
        end = (d.geom_xpos[i, 0] - abs(d.geom_xmat[i, 2]) * e.halves - e.radii).min()
        if end > e.bars[e.next][0] + 0.055:
            e.next += 1


def heat(actor, panel, key, draw=-1, check=None):
    """Replay once. No access to a key, judge or score from a controller."""
    uid, spec = actor["actor"], actor["view"]
    act = load_controller(uid, spec)
    e = reset(panel, key)
    stamp = witness(e)
    if check is not None and stamp != check:
        raise RuntimeError(("Different reset or physics", uid, panel, key, stamp, check))
    amap = spec.startswith("clinic:")
    sensor = None
    if spec != "academy":
        stage = spec.split(":")[1] if spec.startswith("spring:") else "cadence/long"
        sensor = visitors.sensor(e, config(stage), 12)
    noise = None
    if draw >= 0:
        noise = np.random.default_rng([30517, key, draw]).standard_normal((1500, 6), dtype=np.float32)
    actions = sha256()
    while not e.stop:
        if sensor is None:
            x = e.obs()
        elif amap:
            x = sight.combine(e.obs(), sensor.obs(), spec.split(":")[1])
        else:
            x = sensor.obs()
        a = act(x, None if noise is None else noise[e.t])
        actions.update(a.tobytes())
        if sensor is None:
            e.advance(a)
        else:
            visitors.move(e, sensor, a)
        if sensor is None or amap:
            advance_gate(e)
    assert (
        np.isfinite(e.trace[: e.stop + 1]).all()
        and e.stop <= 6000
        and abs(e.stop * 0.002 - e.data.time) < 1.0e-8
    )
    physical_stop = e.stop
    coarse = bool(e.fallen)
    solver = list(e.contacts)
    r, bars = adjudicate(e)
    q = e.trace[: r["stop"] + 1]
    return (
        e,
        r,
        bars,
        q,
        dict(
            actions=actions.hexdigest(),
            trace=sha256(q.tobytes()).hexdigest(),
            solver_stop=physical_stop,
            boundary_fall=int(coarse),
            solver_hit=int(any(t <= r["stop"] for _, t in solver)),
            commands=e.t,
        ),
        stamp,
    )
