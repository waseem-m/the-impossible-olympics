"""Build a portable class copy from an explicit release directory and a Git snapshot."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
LIVE_PATHS = ("arena_runtime", "core", "live", "stadium", "vendor", "sprint80/weights")
SUPPORT = (
    "run",
    "CREDITS.md",
    "requirements.txt",
    "aquatics.py",
    "geometry.py",
    "measure.py",
    "practice.py",
    "running.py",
    "walk.py",
    "learning.py",
    "protocol.py",
    "rules.py",
)
MOVIES = ("Flight_School", "Red_Light_Green_Light", "Graduation_Day")
START = """THE IMPOSSIBLE OLYMPICS     /     CLASS COPY

Extract this folder completely. Keep the project private.

Open academy/index.html in a browser. Start with an audience prediction.
The films, report card, lesson replays, rules quiz and PDF work offline.
The earlier recorded Arena is at arena/Arena.html.

For the genuine live races on Linux open runtime/arena_runtime/README.md.
Here the folder named runtime corresponds to extras in the repository.
You need Python 3.12, the packages in runtime/requirements.txt and SDL2.
Use the project's existing interpreter via OLYMPICS_PYTHON or set up an
isolated environment on a second computer before travelling.

  python3.12 -m venv runtime/.venv
  runtime/.venv/bin/python -m pip install -r runtime/requirements.txt
  runtime/arena_runtime/play --ticket runtime/academy/tickets/rematch.json

If permissions were lost in transfer, restore the three launcher permissions.
  chmod +x runtime/run runtime/live/run runtime/arena_runtime/play

No installation is needed for a screening. The live example film is
runtime/arena_runtime/films/The_Crowd_Experiment.mp4. An audience change
takes effect at the next common control boundary. For a paired comparison
select Without crowd? at the end of a race with an applied change.

The original studies and archives remain separate. The actors here include
the nine classroom ages at seed 3301 for the seven Academy coaches.
The recorded fallback and live races are development exhibitions.

From this directory verify the extracted files with sha256sum -c CHECKSUMS.
"""


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE.parent.parent), *args])


def runtime(revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").strip().decode("ascii")
    paths = [f"extras/{p}" for p in (*LIVE_PATHS, *SUPPORT)]
    content = git("archive", "--format=tar", commit, "--", *paths)
    with tarfile.open(fileobj=BytesIO(content)) as source:
        for e in source:
            if e.isdir():
                continue
            assert e.isfile()
            rel = PurePosixPath(e.name).relative_to("extras")
            yield f"runtime/{rel}", source.extractfile(e).read(), bool(e.mode & 0o111)
    yield "LIVE_REVISION", (commit + "\n").encode(), False


def exhibition(root):
    academy = root / "academy"
    for name in (
        "index.html",
        "Academy.html",
        "Report_Card.html",
        "Jury.html",
        "Jury.json",
        "Academy_Study.pdf",
    ):
        yield "academy/" + name, (academy / name).read_bytes(), False
    for name in MOVIES:
        proof = (HERE / "films" / (name + ".json")).read_bytes()
        content = (academy / (name + ".mp4")).read_bytes()
        assert sha256(content).hexdigest() == json.loads(proof)["sha256"]
        yield f"academy/{name}.mp4", content, False
        yield f"academy/{name}.json", proof, False
    yield "arena/Arena.html", (root / "arena/Arena.html").read_bytes(), False
    yield "START_HERE.txt", START.encode(), False
    stamp = (HERE / "athletes/manifest.json").read_bytes()
    entries = json.loads(stamp)["entries"]
    assert len(entries) == 63 and {r["seed"] for r in entries} == {3301}
    actors = (HERE / "athletes/means-3301.npz").read_bytes()
    assert {r["sha256"] for r in entries} == {sha256(actors).hexdigest()}
    yield "runtime/academy/athletes/manifest.json", stamp, False
    yield "runtime/academy/athletes/means-3301.npz", actors, False
    for name in ("ages", "rematch", "remix"):
        yield (
            f"runtime/academy/tickets/{name}.json",
            (HERE / "tickets" / (name + ".json")).read_bytes(),
            False,
        )


def build(path, release, revision):
    receipts = {}

    def output(key, content, executable):
        rel = PurePosixPath(key)
        assert not rel.is_absolute() and ".." not in rel.parts and key not in receipts
        entry = ZipInfo("Olympics/" + key, (2026, 12, 15, 0, 0, 0))
        entry.create_system = 3
        entry.compress_type = ZIP_DEFLATED
        entry.external_attr = (0o100755 if executable else 0o100644) << 16
        z.writestr(entry, content)
        receipts[key] = sha256(content).hexdigest()

    with ZipFile(path, "x") as z:
        for record in runtime(revision):
            output(*record)
        if release:
            for record in exhibition(release):
                output(*record)
        text = "".join(f"{h}  {k}\n" for k, h in sorted(receipts.items()))
        output("CHECKSUMS", text.encode(), False)
    with ZipFile(path) as z:
        assert len(z.infolist()) == len(receipts)
        for name, h in receipts.items():
            assert sha256(z.read("Olympics/" + name)).hexdigest() == h
    print(len(receipts), "files", path.stat().st_size, "bytes", sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--live-ref", required=True, help="An already verified local revision of the live branch"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--release", type=Path, help="Local release with academy/ and arena/ subdirectories"
    )
    mode.add_argument("--runtime-only", action="store_true")
    options = parser.parse_args()
    build(options.file, options.release, options.live_ref)
