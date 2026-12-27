"""Prepare already-recorded exhibition data. No environment steps or policy calls."""

import base64
import json
import time

from . import store as s
from .scoring import encode


def scenery():
    text = (s.HERE.parent / "arena_live/Arena.html").read_text()
    data = json.JSONDecoder().raw_decode(text.split("const A=", 1)[1].lstrip())[0]
    for n, parts in enumerate(data["art"]):
        for i, uri in enumerate(parts):
            s.atomic(s.LOCAL / f"art{n}-{i}.jpg", base64.b64decode(uri.split(",")[1]))


def archived():
    actors = s.read(s.LOCAL / "actors.json")
    for length in ("primary", "extended"):
        for folder in sorted((s.FX / length / "demo").iterdir()):
            body, sport = folder.name.split("-")
            lists = {}
            for path in sorted(folder.glob("*.json")):
                i = "demo-" + path.stem
                for r in s.read(path)["rows"]:
                    c = dict(
                        key=r["key"],
                        tier=r["tier"],
                        body=body,
                        sport=sport,
                        line=r["distance"],
                        cap={"biped-hurdles": 12, "cat-hurdles": 30}.get(folder.name, 40) * r["repeats"],
                    )
                    if sport == "hurdles":
                        c["bars"] = r["layout"]
                    else:
                        c["zones"] = [
                            [v[k] for k in ("start", "end", "law", "strength")] for v in r["sections"]
                        ]
                    key = f"archive-{folder.name}-{length}-{c['key']}"
                    spec = dict(
                        course=c,
                        id=i,
                        record=actors[i][0],
                        identity="archive-" + actors[i][1]["identity"],
                    )
                    with s.db() as con:
                        j = s.enqueue(con, key, spec, 90)
                        ready = (
                            con.execute("SELECT status FROM jobs WHERE id=?", (j,)).fetchone()[0]
                            == "ready"
                        )
                    if not ready:
                        t = time.monotonic()
                        a = encode(r, c)
                        a["identity"] = spec["identity"]
                        s.commit(j, a, time.monotonic() - t)
                    title = f"Archive · {body} {sport} · {c['line']} m · {c['tier']} {c['key'] % 10 + 1}"
                    lists.setdefault(key, dict(key=key, title=title, mode="lab", archive=True, rows=[]))[
                        "rows"
                    ].append([i, j])
            with s.db() as con:
                con.executemany(
                    "INSERT OR REPLACE INTO lists VALUES (?,?)",
                    [(k, s.dump(v)) for k, v in lists.items()],
                )


if __name__ == "__main__":
    assert s.safe()
    scenery()
    archived()
