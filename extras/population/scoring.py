"""The campaign judge is authoritative. Graphics only sample its recorded poses."""

import base64
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
from fixed_race import courses, lengths, sim
from geometry import axes

from . import store as s

SPOTS = (11.75, 13.0, 13.5, 13.75)


def course(body, sport, n, tier, index=0, edit=None):
    if body not in ("biped", "cat") or sport not in ("running", "hurdles") or n not in (1, 2):
        raise ValueError("Invalid event")
    if tier not in ("ordinary", "hard", "nominal") or not 0 <= index < 10000:
        raise ValueError("Invalid exhibition conditions")
    race = (lengths.PRIMARY if n == 1 else lengths.EXTENDED)[body, sport]
    key = 1722500000 + index
    c = dict(body=body, sport=sport, line=race.line, cap=race.cap, tier=tier, key=key)
    if sport == "running":
        parts = lengths.running(key, tier, False, None, None, n)
        c["zones"] = [
            [round(p.start * race.line, 8), round(p.end * race.line, 8), p.law, p.strength]
            for p in parts
        ]
        if edit is not None:
            if not isinstance(edit, list) or len(edit) > 8:
                raise ValueError("Expected up to eight zones")
            end = 0
            for a, b, law, v in edit:
                if not (
                    0 < a < b < race.line
                    and a >= end
                    and b - a >= race.line * 0.05
                    and law in (1, 2, 3)
                    and courses.EXTREME[law - 1] <= v <= 1
                ):
                    raise ValueError("Check zone order, length (≥5% of track) and strength")
                end = b
            c["zones"] = edit
    else:
        bars = lengths.hurdles(key, body, tier, False, None, None, n)
        c["bars"] = [list(b) for b in bars]
        if edit is not None:
            if len(edit) != len(bars):
                raise ValueError("Obstacle count must be preserved")
            x0 = 0
            for x, h in edit:
                if not (
                    x0 + 3 <= x <= race.line - 2
                    and 10 <= h <= (46 if body == "cat" else 38)
                    and int(h) == h
                ):
                    raise ValueError("Check hurdle height, gap (≥3 m) or finish clearance (≥2 m)")
                x0 = x
            c["bars"] = edit
    if edit is not None:
        c["tier"] = "custom"
    return c


def diagnostic(x):
    if x not in SPOTS:
        raise ValueError(x)
    return dict(
        body="biped",
        sport="hurdles",
        line=24,
        cap=12,
        tier="spacing",
        key=1908000000,
        bars=[[6.0, 12], [x, 22], [20.0, 32]],
    )


def witness(name, x):
    rows = [
        r
        for f in (s.FINAL / "races").glob(f"gap0-*/1/{name}.json")
        for r in s.read(f)["rows"]
        if r["layout"][1][0] == x
    ]
    assert len(rows) == len({r["key"] for r in rows}) == 24
    return next(r for r in rows if r["key"] == 1908000000), [sum(r["finish"] for r in rows), len(rows)]


def simulate(spec):
    rec, c = spec["record"], spec["course"]
    assert c["body"] == rec["body"]
    act = sim.load(rec)
    if rec.get("legacy_clock"):
        # Stage 2 cats were trained with a 256-command clock. Saturate it
        # at zero beyond the old horizon, like the fixed-distance controller.
        original = act

        def act(obs):
            obs = obs.copy()
            obs[-1] = max(0.0, 1.0 - act.step / rec["legacy_clock"])
            act.step += 1
            return original(obs)

        act.step = 0
    if "bars" in c:
        # JSON arrays lose the immutable layout type used by the calibrated reset cache.
        layout = tuple((float(x), int(h)) for x, h in c["bars"])
        r = sim.jump(rec, act, c["key"], layout, c["cap"], True, line=c["line"], native_sensors=True)
        r["layout"] = [list(b) for b in r["layout"]]
        if c["tier"] == "spacing":
            ref, totals = witness(spec["id"], c["bars"][1][0])
            for field in [
                "start",
                "physics",
                "finish",
                "prefix",
                "time",
                "failure",
                "metres",
                "elapsed",
                "layout",
            ]:
                if ref[field] != r[field]:
                    raise ValueError("Spacing parity " + field)
            r["archive"] = totals
    else:
        if c["tier"] == "custom":
            zones = [
                courses.Section(a / c["line"], b / c["line"], law, v) for a, b, law, v in c["zones"]
            ]
        else:
            zones = lengths.running(
                c["key"],
                c["tier"],
                False,
                None,
                None,
                c["line"] // lengths.PRIMARY[c["body"], "running"].line,
            )
        r = sim.run(rec, act, c["key"], zones, c["line"], c["cap"], True)
    return encode(r, c)


def encode(row, c):
    q = np.asarray(row["qpos"], dtype="<f8")
    dt = row["dt"]
    stride = round(0.02 / dt)
    assert abs(stride * dt - 0.02) < 1e-9 and abs((len(q) - 1) * dt - row["elapsed"]) < 1e-7
    idx = np.unique(np.r_[np.arange(0, len(q), stride), len(q) - 1])
    points, radii, _, _ = axes("cat" if c["body"] == "cat" else "walk", q[idx])
    x = np.array(row["trajectory_x"])[idx]
    # One signed delta + local endpoints per pose. Absolute x never limits course length.
    rel = points.copy()
    rel[:, :, :, 0] -= x[:, None, None]
    root = np.rint(x * 4000)
    packed = np.c_[np.diff(root, prepend=0), np.rint(rel.reshape(len(x), -1) * 4000)]
    assert np.isfinite(packed).all() and abs(packed).max() < 32768
    buf = packed.astype("<i2")
    recovered = buf[:, 1:].reshape(points.shape).astype(float) / 4000
    recovered[:, :, :, 0] += np.cumsum(buf[:, 0])[:, None, None] / 4000
    err = abs(points - recovered).max()
    assert err < 0.0005
    out = {
        k: row[k]
        for k in (
            "metres",
            "time",
            "finish",
            "elapsed",
            "failure",
            "physics",
            "start",
            "prefix",
            "archive",
            "commands",
            "entries",
            "fall_onset",
            "dt",
            "recovery",
        )
        if k in row
    }
    out.update(
        course=c,
        frames=len(idx),
        radii=radii.tolist(),
        error_um=round(err * 1e6, 2),
        source=hashlib.sha256(q.tobytes()).hexdigest(),
        samples=base64.b64encode(buf.tobytes()).decode(),
    )
    return out


def consume(custom_only=False):
    row = s.claim(custom_only)
    if row is None:
        return False
    start = time.monotonic()
    try:
        spec = json.loads(row["spec"])
        data = simulate(spec)
        data["identity"] = spec["identity"]
        s.commit(row["id"], data, time.monotonic() - start)
    except Exception:
        s.fail(row, traceback.format_exc())
        traceback.print_exc()
    return True


def worker(slot):
    # Permission is renewed by the generic dispatcher. Finish at most one race after a yield.
    while s.safe():
        grant = s.read(s.LOCAL / "grant.json")
        if (
            time.time() - grant["at"] > 75
            or slot >= grant["count"]
            or not Path("/proc", str(grant["pid"])).exists()
            or not consume()
        ):
            break


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "--slot" and sys.argv[2] == "hpo.score":
        worker(int(sys.argv[3]))
