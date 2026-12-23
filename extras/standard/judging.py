"""Second rule implementation, two collision witnesses and resolution diagnostics."""

import numpy as np
from academy import exam, examine, umpire
from geometry import distance
from . import courses
from .venue import heat


def first(indices):
    return int(indices[0]) if len(indices) else -1


def independently(e):
    """Do not call judge(), interval(), or read its decisions or saved passages."""
    timeline = e.trace[: e.stop + 1]
    safe = (timeline[:, 1] > 0.8) & (timeline[:, 1] < 2) & (np.abs(timeline[:, 2]) < 1)
    bad = first(np.flatnonzero(~safe))
    stop = e.stop if bad < 0 else bad
    q = timeline[: stop + 1]
    points = exam.centres(q)
    heights = np.minimum(points[:, :, 0, 1], points[:, :, 1, 1]) - e.radii
    support = np.minimum(heights[:, 3], heights[:, 6]) < 0
    air = np.all(heights >= 0.015, axis=1)
    tail = np.minimum(points[:, :, 0, 0], points[:, :, 1, 0]) - e.radii
    legal = []
    endpoints = []
    decisions = []
    for j, (x, h) in enumerate(e.bars):
        idx = np.flatnonzero(np.abs(q[:, 0] - x) < 1.6)
        hit = np.empty(0, dtype=int)
        if len(idx):
            hit = idx[(distance(points[idx], e.radii, x, h) < -1.0e-9).any(axis=1)]
        contact = len(hit) > 0 or any(g == j and t <= stop for g, t in e.contacts)
        passed = bool(np.any(np.all(tail > x + 0.055, axis=1)))
        mid = first(np.flatnonzero(q[:, 0] >= x))
        stable = False
        if mid >= 0 and air[mid]:
            before = np.flatnonzero(~air[:mid])
            off = int(before[-1]) + 1 if len(before) else 0
            after = np.flatnonzero(~air[mid:])
            land_bound = mid + int(after[0]) if len(after) else len(q)
            anchor = first(np.flatnonzero(support[land_bound:]))
            if anchor >= 0:
                touchdown = anchor + land_bound
                # Compare integer endpoint differences to the locked seconds.
                stable = (
                    land_bound - off >= 41
                    and anchor + 1 <= 125
                    and touchdown + 100 <= stop - int(bad >= 0)
                    and support[:off].any()
                )
        legal.append(int(passed and not contact and stable))
        endpoints.append(tuple(map(int, hit)))
        decisions.append((int(contact), int(passed)))
    prefix = next((i for i, ok in enumerate(legal) if not ok), len(legal))
    win = int(bad < 0 and q[-1, 0] >= 24 and prefix == 3)
    return dict(
        stop=stop,
        fall=bad,
        success=win,
        prefix=prefix,
        legal=legal,
        endpoints=endpoints,
        decisions=decisions,
    )


def certified(actor, panel, key, draw=-1, check=None, final=True, force=False):
    e, r, b, q, meta, witness = heat(actor, panel, key, draw, check)
    other = independently(e)
    assert all(r[n] == other[n] for n in ("stop", "fall", "success", "prefix")), (actor, r, other)
    assert other["legal"] == [v["jump"] for v in b]
    assert other["decisions"] == [(int(v["hit"] >= 0), int(v["passed"] >= 0)) for v in b]
    flags = int((r["fall"] >= 0) != bool(meta["boundary_fall"]))
    # Training also accumulates solver contacts at 2 ms close to each gate.
    # The downsampled endpoint-only audit below is intentionally stricter
    # about timing than the training proxy, and is not its implementation.
    hit2 = any(other["endpoints"])
    hit8 = any(any(t % 4 == 0 or t == r["stop"] for t in hit) for hit in other["endpoints"])
    sweep, mm = ("", "")
    if (final or force) and r["success"]:
        sweep, mm = examine.safety(e, q, b)
    solver = bool(meta["solver_hit"])
    danger = sweep == "overlap" or (mm != "" and mm <= 1.0)
    audit = force or (
        final
        and (key % 96 == courses.BASE["final"] % 96 or flags or solver != hit2 or hit2 != hit8 or danger)
    )
    if audit:
        native = umpire.rebuild(e, q)
        assert all(
            (a["jump"], a["hit"] >= 0, a["passed"] >= 0) == (d["jump"], d["hit"] >= 0, d["passed"] >= 0)
            for a, d in zip(native, b, strict=True)
        ), (actor, panel, key, b, native)
    assert r["status"] in ("pass", "contact", "fall", "timeout", "invalid")
    return dict(
        actor=actor["actor"],
        panel=panel,
        key=key,
        draw=draw,
        **{
            n: r[n]
            for n in ("success", "prefix", "metres", "status", "stop", "finish", "fall", "hit", "jumps")
        },
        **meta,
        early_ticks=e.stop - r["stop"],
        fall_mismatch=flags,
        endpoint2=int(hit2),
        endpoint8=int(hit8),
        native=int(audit),
        sweep=sweep,
        mm=mm,
        strict=int(bool(r["success"]) and not danger)
    )
