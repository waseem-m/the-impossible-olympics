"""Build a self-contained classroom edition from verified, fully prepared fields."""

import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

from . import server
from . import store as s


def b64(data):
    return base64.b64encode(data).decode("ascii")


def inline_js():
    # Keep the module bindings intact when served from file:// with no local server.
    modules = {}
    for name in ("render", "plot", "present", "main"):
        raw = (s.HERE / "web" / f"{name}.js").read_text()
        for tag, url in modules.items():
            raw = raw.replace(f"./{tag}.js", url)
        modules[name] = "data:text/javascript;base64," + b64(raw.encode())
    return modules["main"]


REQUIRED = {
    "walkernominal",
    "catsordinary",
    "originalnominal",
    "memAcademy",
    "pophurdles2",
    "repeat4",
    "careercloud",
    "width1ordinary",
    "width1hard",
    "width2ordinary",
    "width2hard",
    "gap11.75",
    "gap13.0",
    "gap13.5",
    "gap13.75",
    "biped-running-1-hard",
    "cat-running-1-hard",
    "cat-hurdles-1-ordinary",
    "biped-hurdles-1-ordinary",
    "biped-running-2-ordinary",
    "cat-hurdles-2-hard",
    "cat-running-2-ordinary",
    "archive-biped-hurdles-primary-1722500000",
}


def edition(path, preview=False):
    if not s.safe():
        raise OSError("Preserve the archive reserve")
    catalog = server.listings()
    include = REQUIRED
    subset = [
        item for item in catalog["lists"] if item["key"] in include and item["size"] == item["ready"]
    ]
    missing = include - {v["key"] for v in subset}
    if missing and not preview:
        raise RuntimeError(f"Pending classroom fields: {sorted(missing)}")
    if not subset:
        raise RuntimeError("No recorded fields")
    data = {"field/" + item["key"]: server.field(item["key"]) for item in subset}
    jobs = {r["job"] for doc in data.values() for r in doc["members"]}
    tags = {}
    with s.db() as db:
        for key in jobs:
            blob = s.pack(key).read_bytes()
            receipt = json.loads(db.execute("SELECT summary FROM jobs WHERE id=?", (key,)).fetchone()[0])
            assert hashlib.sha256(blob).hexdigest() == receipt["sha"]
            tags[key] = b64(blob)
    data.update(
        catalog=dict(lists=subset, counts=dict(ready=len(tags)), version="portable"),
        evidence=s.read(s.LOCAL / "metrics.json"),
    )
    web = s.HERE / "web"
    html = (web / "index.html").read_text()
    css = (web / "look.css").read_text()

    def font(match):
        value = b64((s.HERE.parent / "stadium/fonts" / match.group(1)).read_bytes())
        return "url(data:font/ttf;base64," + value + ")"

    css = re.sub(r"""url\(["']?/(Lato-[A-Za-z]+\.ttf)["']?\)""", font, css)
    html = re.sub(r'<link rel="stylesheet" href="look.css"\s*/?>', "<style>" + css + "</style>", html)
    art = {
        "/" + p.name: "data:image/jpeg;base64," + b64(p.read_bytes()) for p in s.LOCAL.glob("art?-?.jpg")
    }
    setup = (
        """<script>
    async function inflate(value){
        const bytes=Uint8Array.from(atob(value),x=>x.charCodeAt(0))
        const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
        return new Response(stream).json()
    }
    const docs=inflate('"""
        + b64(gzip.compress(s.dump(data).encode(), mtime=0))
        + """')
    const clips="""
        + s.dump(tags)
        + """;
    window.art="""
        + s.dump(art)
        + """;
    window.portable=async (path,params)=>path==='pack'?Promise.all(params.map(k=>inflate(clips[k]))):structuredClone((await docs)[path])
    </script>
    <script type="module" src="__MODULE__"></script>"""
    )
    setup = setup.replace("__MODULE__", inline_js())
    html = html.replace('<script type="module" src="main.js"></script>', setup)
    assert "window.portable" in html and "url(/Lato" not in html
    s.atomic(path, html.encode())
    print(
        f"{path} · {len(subset)} fields · {len(tags)} verified tapes · {path.stat().st_size / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--out", type=Path, default=s.LOCAL / "Population Arena.html")
    args = parser.parse_args()
    edition(args.out, args.preview)
