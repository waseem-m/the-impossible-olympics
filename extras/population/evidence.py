"""Aggregate only posted, checksum-linked evidence. Exhibition races never enter these panels."""

from statistics import fmean

from . import store as s
from .inventory import PARENTS, d, selected, sha


def metric(rows, parent):
    if len(rows) != len(parent):
        raise ValueError("Unequal race counts")
    joint = []
    speed = []
    for r, p in zip(rows, parent, strict=True):
        if any(r[k] != p[k] for k in ("key", "layout", "tier", "physics", "start", "distance")):
            raise ValueError("Mismatched evidence")
        if r["finish"]:
            speed.append(r["distance"] / r["time"])
            if p["finish"]:
                joint.append((speed[-1], p["distance"] / p["time"]))
    return dict(
        won=len(speed),
        n=len(rows),
        rate=len(speed) / len(rows),
        speed=fmean(speed) if speed else None,
        joint=len(joint),
        pace=sum(a for a, b in joint) / sum(b for a, b in joint) - 1 if len(joint) >= 20 else None,
        progress=fmean(min(1, r["metres"] / r["distance"]) for r in rows),
    )


def aggregate(root, stage, dist, actor, rec, seal=None):
    rows = []
    sources = []
    for t in d.core.STAGES if seal else [stage]:
        path = root / "races" / t / str(dist) / f"{actor}.json"
        doc = s.read(path)
        if seal:
            assert doc["lock"] == seal
        assert doc["checkpoint"] == rec["checksum"] and doc["id"] == actor
        assert doc["adapter"] == d.data.VERSION
        assert doc["identity"] == d.data.identity(rec)
        rows.extend(doc["rows"])
        sources.append(sha(path))
    assert len({x["key"] for x in rows}) == len(rows)
    return {k: [r for r in rows if r["tier"] == k] for k in d.data.TIERS}, sources


def refresh(entries):
    out = s.LOCAL / "metrics.json"
    report = s.read(out) if out.is_file() else {}
    report["selection"] = selected()
    report["grid"] = list(d.GRID)
    for tag, base in [("II", s.II), ("III", s.III)]:
        done = base / "complete.json"
        closed = done.is_file()
        seal = None
        if closed:
            sealed = s.read(done)
            assert sealed.get("hashes", sealed)["verdict"] == sha(base / "verdict.json")
            seal = sha(base / "confirmation-lock.json")
        # II has all original widths and parents. III contributes only new matched
        # dev/validation rows, plus its own distinct set of closed confirmation rows.
        ids = [i for i, (_, r) in entries.items() if r.get("study") == tag]
        if tag == "II":
            ids += PARENTS
        for stage in ("dev", "validation", *([tag] if closed else [])):
            use = seal if stage == tag else None
            field = ids
            if use:
                refs = s.read(base / "confirmation-lock.json")["records"]
                field = [i for i in entries if i in refs or i == "Mix2B"]
            for n in (1, 2):
                target = report.setdefault(stage + str(n), {})
                missing = [i for i in field if i not in target]
                if not missing:
                    continue
                anchor = base if use else s.II
                parents = {p: aggregate(anchor, stage, n, p, entries[p][0], use)[0] for p in PARENTS}
                for i in missing:
                    r, m = entries[i]
                    p = m.get("parent")
                    data, src = aggregate(base, stage, n, d.depth.MIX_B if i == "Mix2B" else i, r, use)
                    match = parents.get(p, data)
                    target[i] = {tier: metric(rows, match[tier]) for tier, rows in data.items()}
                    if p not in PARENTS:
                        for x in target[i].values():
                            x["pace"] = None
                    target[i]["receipts"] = src
        for i in ids:
            diag = report.setdefault("diagnostics", {})
            if i not in PARENTS and i not in diag:
                doc = s.read(base / "diagnostics" / f"{i}.json")
                assert doc["age"] == entries[i][1]["age"]
                diag[i] = {k: doc[k] for k in ["explained_variance", "rmse", "bias", "actor_delta_l2"]}
    s.atomic(out, s.dump(report).encode())


if __name__ == "__main__":
    refresh(s.read(s.LOCAL / "actors.json"))
