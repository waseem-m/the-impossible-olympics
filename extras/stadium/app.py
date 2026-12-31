"""Single-window, loopback-only exhibition application. No research services."""

import argparse
import json
import mimetypes
import re
import subprocess
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import performance
from .favourites import Favourites
from .catalog import (
    ENGINE,
    HERE,
    HOME,
    MOVIES,
    bundle,
    check,
    dump,
    prepare,
    snapshot,
    verify_sources,
)

VIDEO_PATHS = {f"/video/{i}": path for i, path in enumerate(MOVIES.values())}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            # Chrome may cancel a keep-alive connection when switching films.
            self.close_connection = True

    def log_message(self, *args):
        pass

    def send(self, blob, mime="application/json", code=200, region=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(blob)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'self'; object-src 'none'",
        )
        if region:
            self.send_header("Content-Range", region)
        self.end_headers()
        self.wfile.write(blob)

    def asset(self, p):
        if not p.is_file():
            return self.send_error(404)
        return self.send(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def video(self, path):
        size = path.stat().st_size
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        a, b = (int(m[1]), min(size - 1, int(m[2] or size - 1))) if m else (0, size - 1)
        if not 0 <= a <= b < size:
            return self.send_error(416)
        with path.open("rb") as src:
            src.seek(a)
            return self.send(
                src.read(b - a + 1),
                "video/mp4",
                206 if m else 200,
                f"bytes {a}-{b}/{size}" if m else None,
            )

    def serve(self, post):
        s = self.server
        check(self.headers.get("Host") == s.authority, "Loopback only")
        path = urlsplit(self.path).path
        if post:
            check(
                self.headers.get("Origin") == "http://" + s.authority
                and self.headers.get_content_type() == "application/json",
                "Local requests only",
            )
            n = int(self.headers["Content-Length"])
            check(0 < n <= 65536, "Invalid request")
            p = json.loads(self.rfile.read(n))
            if path == "/api/pack":
                return self.send(bundle(s.data, p))
            if path == "/favourites":
                return self.send(dump(s.favourites.update(p["id"], p["starred"])))
            with s.gate:
                if path == "/race/course":
                    out = s.make(p)
                elif path == "/race/start":
                    out = s.session.start(p)
                elif path == "/race/action":
                    out = s.session.command(p)
                else:
                    return self.send_error(404)
                return self.send(dump(out))

        if path == "/performance":
            return self.send(s.performance)
        if path == "/favourites":
            return self.send(dump(s.favourites.listed()))
        if path == "/library":
            return self.send(s.library)
        if path == "/api/catalog":
            return self.send(dump(dict(lists=s.data["lists"], offline=True, counts={}, cutoff=1)))
        if path == "/api/evidence":
            return self.send(s.metrics)
        if path.startswith("/api/field/"):
            return self.send(dump(s.data["fields"][path.split("/")[-1]]))
        if re.fullmatch("/art[0-3]-[01].jpg", path):
            return self.asset(HOME / path[1:])
        if re.fullmatch(r"/Lato-(BlackItalic|Black|Regular|Bold)\.ttf", path):
            return self.asset(HERE / "fonts" / path[1:])
        if path in VIDEO_PATHS:
            return self.video(VIDEO_PATHS[path])
        if path == "/studio":
            html = (ENGINE / "population/web/index.html").read_text()
            return self.send(
                html.replace(
                    '<script type="module"', '<script src="/bridge.js"></script><script type="module"'
                ).encode(),
                "text/html; charset=utf-8",
            )
        if path in ("/main.js", "/render.js", "/present.js", "/plot.js", "/look.css"):
            return self.asset(ENGINE / "population/web" / path[1:])
        if path in (
            "/",
            "/style.css",
            "/ui.js",
            "/bridge.js",
            "/stadium.js",
            "/discovery.mjs",
            "/scores.js",
        ):
            return self.asset(HERE / "web" / (path[1:] or "index.html"))
        self.send_error(404)

    def handle_request(self, post):
        try:
            self.serve(post)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            if not isinstance(e, (ValueError, KeyError)):
                traceback.print_exc()
            self.close_connection = True
            self.send(
                dump(
                    {
                        "error": str(e)
                        if isinstance(e, ValueError)
                        else "Unavailable selection. Check the local library."
                    }
                ),
                code=400,
            )

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)


def server(port, research=False):
    from .sessions import Session, course

    data = snapshot()
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.authority = "127.0.0.1:" + str(s.server_port)
    s.gate = threading.Lock()
    s.data, s.make, s.session = data, course, Session(data, research)
    roster = [
        performance.public_entry(a, data["records"][k])
        for k, a in data["roster"].items()
        if research or not a["archive"]
    ]
    s.favourites = Favourites(HOME, (a["id"] for a in roster))
    s.library = dump(
        dict(
            roster=roster,
            films=list(MOVIES),
            lists=data["lists"],
            research=research,
        )
    )
    s.performance = dump(performance.load(data, research))
    s.metrics = dump(data["evidence"])
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare", action="store_true", help="Verify and export existing replays, then exit"
    )
    parser.add_argument(
        "--research", action="store_true", help="Include archived controls in the library"
    )
    parser.add_argument("--serve", action="store_true", help="Only run the local web server")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--index", action="store_true", help="Refresh score filters from existing verified evidence"
    )
    args = parser.parse_args()
    if args.prepare:
        prepare()
        if not args.index:
            return
    verify_sources()
    if not (HOME / "current").exists():
        prepare()
    if args.index:
        return performance.prepare()
    with (
        server(args.port, args.research) as s,
        tempfile.TemporaryDirectory(prefix="chrome-", dir=HOME) as profile,
    ):
        url = "http://" + s.authority + "/"
        print("Unified Arena", url, flush=True)
        try:
            if args.serve:
                s.serve_forever()
            else:
                t = threading.Thread(target=s.serve_forever, daemon=True)
                t.start()
                try:
                    subprocess.run(
                        [
                            "google-chrome",
                            "--user-data-dir=" + profile,
                            "--no-first-run",
                            "--no-default-browser-check",
                            "--disable-background-networking",
                            "--disable-gpu",
                            "--disable-webgl",
                            "--start-fullscreen",
                            "--app=" + url,
                        ],
                        check=True,
                    )
                finally:
                    s.shutdown()
        finally:
            with s.gate:
                s.session.stop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
