"""Fail closed on a partial field, mixed panel or incorrect diagnostic trajectory."""

import json
from collections import Counter

from . import server
from . import store as s


def validate():
    actors = server.cached("actors.json")
    m = server.cached("metrics.json")
    catalog = server.listings()
    ready = {x["key"] for x in catalog["lists"] if x["ready"] == x["size"]}
    pending = {x["key"]: x["size"] - x["ready"] for x in catalog["lists"] if x["ready"] < x["size"]}
    result = {"pending": pending, "ready": len(ready), "counts": catalog["counts"]}
    errors = []
    for key in sorted(ready):
        doc = server.field(key)
        rows = doc["members"]
        course = rows[0]["course"]
        # geometry_hash also includes qpos and qvel. Compare it within each reset.
        assert len({s.dump({k: v for k, v in r["course"].items() if k != "key"}) for r in rows}) == 1, (
            key
        )
        assert len({(r["course"]["key"], r["start"], r["physics"]) for r in rows}) == len(
            {r["course"]["key"] for r in rows}
        )
        assert max(r["error_um"] for r in rows) < 500
        if key in ("walkernominal", "catsnominal", "memAcademy"):
            counts = Counter(r["age"] for r in rows)
            ages, n, roots = {
                "walkernominal": (25, 2, 1),
                "catsnominal": (9, 3, 1),
                "memAcademy": (24, 112, 16),
            }[key]
            assert len(counts) == ages and set(counts.values()) == {n}
            assert len({r["identity"] for r in rows if r["age"] == 0}) == roots
        if key.startswith("gap"):
            x = doc["spot"]
            expected = {
                11.75: [7.702, None],
                13.0: [6.886, 6.478],
                13.5: [None, 6.566],
                13.75: [7.804, 6.624],
            }[x]
            for r, t in zip(rows, expected, strict=True):
                if t is None:
                    assert r["failure"] == "contact" and r["prefix"] == 1
                else:
                    assert abs(r["time"] - t) < 1e-8
            assert (
                list(map(lambda a: a["archive"][0], rows))
                == {11.75: [24, 3], 13.0: [24, 24], 13.5: [4, 24], 13.75: [24, 21]}[x]
            )
        if key.startswith("width"):
            ids = {r["id"] for r in rows}
            for label, info in m["selection"].items():
                assert len(info["selected"]) == (21 if label == "II" else 27)
                assert set(info["selected"] + info["nominees"]) <= ids
                if (s.II if label == "II" else s.III).joinpath("complete.json").exists():
                    assert all(set(info["selected"]) <= m.get(label + str(n), {}).keys() for n in (1, 2))
        if key.startswith("repeat"):
            assert len({r["start"] for r in rows}) == doc["repeated"]
        if doc.get("history") == "critic":
            for r in rows:
                if r.get("width"):
                    for panel in ("dev", "validation"):
                        assert r["id"] in m[panel + str(course["line"] // 24)]
    for tag in ("II", "III"):
        if not (s.II if tag == "II" else s.III).joinpath("complete.json").is_file():
            assert not any(tag + str(n) in m for n in (1, 2))
    with s.db() as db:
        for broken in db.execute("SELECT id,error FROM jobs WHERE status='failed' LIMIT 8"):
            errors.append([broken[0], broken[1].splitlines()[-1]])
    result.update(failures=errors, actors=len(actors), selections=list(m["selection"]))
    s.atomic(s.LOCAL / "audit.json", s.dump(result).encode())
    print(json.dumps({k: v for k, v in result.items() if k != "pending"}))
    if errors:
        raise RuntimeError("Inspect audit.json and evaluation.log")


if __name__ == "__main__":
    validate()
