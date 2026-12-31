"""Loopback-only player. The browser can request registered identities, never paths or checkpoint bytes."""

import gzip
import hashlib
import json
import re
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import store as s


@lru_cache(maxsize=4)
def load(path, stamp):
    return s.read(path)


def cached(name):
    path = s.LOCAL / name
    return load(path, path.stat().st_mtime_ns)


def listings():
    with s.db() as db:
        status = {r[0]: r[1] for r in db.execute("SELECT id,status FROM jobs")}
        pending = s.counts(db)
        items = []
        for (r,) in db.execute("SELECT data FROM lists ORDER BY id"):
            doc = json.loads(r)
            rows = doc.pop("rows")
            doc.update(
                size=len(rows),
                ready=sum(status[j] == "ready" for _, j in rows),
                failed=sum(status[j] == "failed" for _, j in rows),
            )
            items.append(doc)
        seconds = db.execute(
            "SELECT avg(json_extract(summary,'$.wall')) FROM jobs WHERE priority<90 AND status='ready'"
        ).fetchone()[0]
    grant = s.LOCAL / "grant.json"
    state = s.read(grant) if grant.exists() else {}
    if time.time() - state.get("at", 0) > 90:
        state = {}
    return dict(
        lists=items,
        counts=pending,
        slots=state,
        seconds=seconds,
        version=(s.LOCAL / "actors.json").stat().st_mtime_ns,
    )


def field(key):
    actors = cached("actors.json")
    with s.db() as db:
        doc = db.execute("SELECT data FROM lists WHERE id=?", (key,)).fetchone()
        if not doc:
            raise ValueError("Unknown playlist")
        doc = json.loads(doc[0])
        rows = db.execute(
            """SELECT j.id,status,summary FROM jobs j JOIN refs ON job=j.id WHERE name=?""", (key,)
        )
        jobs = {r[0]: (r[1], json.loads(r[2]) if r[2] else {}) for r in rows}
        members = []
        for i, j in doc.pop("rows"):
            status, summary = jobs[j]
            m = dict(actors[i][1], job=j, status=status)
            for k in [
                "course",
                "finish",
                "failure",
                "elapsed",
                "time",
                "prefix",
                "metres",
                "archive",
                "start",
                "physics",
                "error_um",
            ]:
                if k in summary:
                    m[k] = summary[k]
            members.append(m)
        doc["members"] = members
    return doc


def custom(params, *, capacity=None):
    from .inventory import playlist
    from .scoring import course

    if not (capacity or s.safe)() or not (s.LOCAL / "enabled").is_file():
        raise ValueError("No scoring capacity or insufficient disk headroom")
    actors = cached("actors.json")
    ids = list(dict.fromkeys(params["ids"]))
    if not 1 <= len(ids) <= 1500:
        raise ValueError("Choose 1–1,500 policies")
    c = course(
        params["body"],
        params["sport"],
        int(params["length"]),
        params["tier"],
        int(params["index"]),
        params.get("edit"),
    )
    for i in ids:
        m = actors[i][1]
        if (
            m["body"] != c["body"]
            or m["group"] == "demo"
            or (m.get("event") or (m["body"] + "-" + actors[i][0].get("sport", "hurdles")))
            != c["body"] + "-" + c["sport"]
        ):
            raise ValueError("Incompatible field")
    key = "custom-" + s.digest([ids, c])[:18]
    with s.db() as db:
        db.execute("BEGIN IMMEDIATE")
        playlist(
            db,
            key,
            f"Custom · {c['body']} {c['sport']} · {c['line']} m · {key[-4:]}",
            "lab",
            actors,
            [(i, c) for i in ids],
            0,
            custom=True,
        )
    return dict(key=key)


def cancel(key):
    if not re.fullmatch("custom-[a-f0-9]{18}", key):
        raise ValueError("Only custom exhibitions can be cancelled")
    with s.db() as db:
        db.execute("DELETE FROM refs WHERE name=?", (key,))
        db.execute("DELETE FROM lists WHERE id=?", (key,))
    return dict(cancelled=key)


def stream(ids):
    if not isinstance(ids, list) or not 1 <= len(ids) <= 64:
        raise ValueError("Invalid replay batch")
    blocks = []
    with s.db() as db:
        for key in ids:
            if not re.fullmatch("[a-f0-9]{64}", key):
                raise ValueError("Invalid ID")
            row = db.execute("SELECT summary FROM jobs WHERE id=? AND status='ready'", (key,)).fetchone()
            if not row:
                raise ValueError("Race is still being prepared")
            blob = s.pack(key).read_bytes()
            if hashlib.sha256(blob).hexdigest() != json.loads(row[0])["sha"]:
                raise ValueError("Replay integrity error")
            blocks.append(gzip.decompress(blob))
    return b"[" + b",".join(blocks) + b"]"


class Player(BaseHTTPRequestHandler):
    submit = staticmethod(custom)
    catalog = staticmethod(listings)
    def log_message(self, *args):
        pass

    def emit(self, raw, mime="application/json", code=200, immutable=False):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "max-age=86400" if immutable else "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def handle_api(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            raise ValueError("Use loopback URL")
        path = urlsplit(self.path).path.lstrip("/")
        if self.command == "POST":
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 180000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Bad request")
            args = json.loads(self.rfile.read(size))
            if path == "api/pack":
                return self.emit(stream(args))
            return self.emit(s.dump({"api/custom": self.submit, "api/cancel": cancel}[path](args)).encode())
        if path == "api/catalog":
            return self.emit(s.dump(self.catalog()).encode())
        if path == "api/evidence":
            return self.emit((s.LOCAL / "metrics.json").read_bytes())
        if path.startswith("api/field/"):
            return self.emit(s.dump(field(path.split("/")[-1])).encode())
        if path == "api/roster":
            return self.emit(
                s.dump([m for _, m in cached("actors.json").values() if m["group"] != "demo"]).encode()
            )
        if not path:
            path = "index.html"
        mime = {
            "html": "text/html; charset=UTF-8",
            "js": "text/javascript",
            "css": "text/css",
            "jpg": "image/jpeg",
            "ttf": "font/ttf",
            "mp4": "video/mp4",
        }
        if re.fullmatch(r"art[0-3]-[01]\.jpg", path):
            file = s.LOCAL / path
        elif re.fullmatch(r"Lato-(BlackItalic|Black|Bold|Regular)\.ttf", path):
            file = s.HERE.parent / "stadium/fonts" / path
        elif re.fullmatch(r"[a-z]+\.(html|js|css)", path):
            file = s.HERE / "web" / path
        else:
            return self.send_error(404)
        return self.emit(
            file.read_bytes(), mime[file.suffix[1:]], immutable=file.suffix in (".jpg", ".ttf")
        )

    def do_GET(self):
        try:
            self.handle_api()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, TypeError, ValueError, AssertionError, IndexError) as exc:
            self.emit(s.dump(dict(error=str(exc))).encode(), code=400)
        except FileNotFoundError:
            self.send_error(404)

    do_POST = do_GET


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8729)
    args = parser.parse_args()
    s.init()
    print(f"Population Arena · http://127.0.0.1:{args.port}/")
    ThreadingHTTPServer(("127.0.0.1", args.port), Player).serve_forever()
