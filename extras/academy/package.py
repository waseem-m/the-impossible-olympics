"""Build a portable class copy from an explicit release directory and a Git snapshot."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from tempfile import TemporaryFile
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
MOVIES = (
    "Flight_School",
    "Red_Light_Green_Light",
    "Graduation_Day",
    "The_Lane_Swap",
    "The_Second_Clock",
)
START = """THE IMPOSSIBLE OLYMPICS     /     CLASS COPY

Extract this folder completely. Keep the project private.

"""
FILMS = """Open academy/index.html in a browser. Start with an audience prediction.
Pick a coach with keys 1 to 5, play Graduation Day and reveal the class scores.
Then try Red Light, Green Light. Did the student fall or run away from home?
The films, report card, lesson replays, rules quiz and PDF work offline.
The earlier recorded Arena is at arena/Arena.html.

To race three students live on their original 24 m course use the same
Python and SDL setup below, then run
  runtime/academy/play
  runtime/academy/play --clock
Press R to draw a new start or D for the filmed one. Use C to switch
between three coaches and a paired test of the time signal. Both lanes
have 12 real race seconds. Press Space to start or pause. After the race
S replays at quarter speed. The left and right keys step through that
replay in 2 ms increments. Fresh receipts go in runtime/results/academy.
If needed, chmod +x runtime/academy/play. The full version includes
halfway and graduation checkpoints for all 16 Academy training seeds.
To add the other 15 students per coach to the configurable live Arena use
  runtime/arena_runtime/play --library runtime/academy/graduates
Check the classroom rehearsals from the extracted Olympics folder with
  runtime/academy/play --verify runtime/academy/evidence/final-x11.json
  runtime/arena_runtime/play --verify runtime/academy/evidence/crowd-x11.json

"""
PRACTICE = """Open academy/Academy.html in a browser for 441 recorded trials.
Use keys 1 to 4 for quick comparisons or try the training sliders.
This small copy leaves the study PDF, quiz and Academy films out.

"""
LIVE = """For the genuine live races on Linux open runtime/arena_runtime/README.md.
Here the folder named runtime corresponds to extras in the repository.
You need Python 3.12, the packages in runtime/requirements.txt and SDL2.
Use the project's existing interpreter via OLYMPICS_PYTHON or set up an
isolated environment on a second computer before travelling.

  python3.12 -m venv runtime/.venv
  runtime/.venv/bin/python -m pip install -r runtime/requirements.txt
  runtime/arena_runtime/play

At the starting line press Q for the challenges. Try 5, 6 and 7. Each
choice sets up a new race. Press Space to start it. To enter from a file,
  runtime/arena_runtime/play --ticket runtime/academy/tickets/rematch.json

Try ages.json for a flat sprint between three versions of one student, or
remix.json for equal amounts of practice in different orders. Recheck any
unchanged rehearsal with the saved settings and hashes. For example,
  runtime/arena_runtime/play --verify runtime/academy/tickets/receipts/ages.json

If permissions were lost in transfer, restore the three launcher permissions.
  chmod +x runtime/run runtime/live/run runtime/arena_runtime/play

No installation is needed for a screening. The live example film is
runtime/arena_runtime/films/The_Crowd_Experiment.mp4. An audience change
takes effect at the next common control boundary. For a paired comparison
select Without crowd? at the end of a race with an applied change.

The original studies and archives remain separate. The actors here include
the nine classroom ages at seed 3301 for the seven Academy coaches.
Recorded trials and live races serve different purposes. Keep exhibitions
separate from scored exams.

From this directory verify the extracted files with sha256sum -c CHECKSUMS.
"""


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE.parent.parent), *args])


def runtime(commit):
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
    # A classroom must not combine an old exam or jury with the new films.
    for name in ("Academy.html", "Report_Card.html", "Jury.html", "Jury.json"):
        if (academy / name).read_bytes() != (HERE / "classroom" / name).read_bytes():
            raise ValueError(f"The release has a different classroom file: {name}")
    paper = "Academy_Study.pdf"
    if (academy / paper).read_bytes() != (HERE.parent / "output/pdf" / paper).read_bytes():
        raise ValueError("Use the matching Academy study PDF")
    for name in (
        "index.html",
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


def screenings(commit):
    """Keep repository-relative paths so the original screening room works offline."""
    yield "arena/Arena.html", git("show", commit + ":extras/arena_live/Arena.html"), False
    paper = "output/pdf/Academy_Study.pdf"
    yield "runtime/" + paper, (HERE.parent / paper).read_bytes(), False
    for name in ("index.html", "Report_Card.html", "Jury.html", "Jury.json"):
        yield "runtime/academy/classroom/" + name, (HERE / "classroom" / name).read_bytes(), False
    for name in MOVIES:
        proof = (HERE / "films" / (name + ".json")).read_bytes()
        receipt = (HERE / "films" / (name + "-copy.json")).read_bytes()
        clip = (HERE / "films" / (name + ".mp4")).read_bytes()
        meta = json.loads(receipt)
        assert meta["master_sha256"] == json.loads(proof)["sha256"]
        assert meta["copy_sha256"] == sha256(clip).hexdigest()
        base = "runtime/academy/films/" + name
        yield base + ".mp4", clip, False
        yield base + ".json", proof, False
        yield base + "-copy.json", receipt, False


def practice(full, screening=False):
    intro = FILMS if full else PRACTICE
    booklet = "runtime/academy/classroom/" if screening else "academy/"
    if screening:
        intro = intro.replace("academy/index.html", booklet + "index.html")
    yield "START_HERE.txt", (START + intro + LIVE).encode(), False
    yield booklet + "Academy.html", (HERE / "classroom/Academy.html").read_bytes(), False
    stamp = (HERE / "athletes/manifest.json").read_bytes()
    entries = json.loads(stamp)["entries"]
    assert len(entries) == 63 and {r["seed"] for r in entries} == {3301}
    actors = (HERE / "athletes/means-3301.npz").read_bytes()
    assert {r["sha256"] for r in entries} == {sha256(actors).hexdigest()}
    yield "runtime/academy/athletes/manifest.json", stamp, False
    yield "runtime/academy/athletes/means-3301.npz", actors, False
    if full:
        for name in ("final-x11.json", "crowd-x11.json"):
            yield "runtime/academy/evidence/" + name, (HERE / "evidence" / name).read_bytes(), False
        for name in (
            "__init__.py",
            "environment.py",
            "exam.py",
            "bell.py",
            "live_match.py",
            "match_art.py",
            "play",
        ):
            yield "runtime/academy/" + name, (HERE / name).read_bytes(), name == "play"
        folder = HERE / "graduates"
        stamp = (folder / "manifest.json").read_bytes()
        entries = json.loads(stamp)["entries"]
        assert len(entries) == 210 and {r["unit"] for r in entries} == {64, 128}
        yield "runtime/academy/graduates/manifest.json", stamp, False
        for seed in range(3302, 3317):
            name = f"means-{seed}.npz"
            actors = (folder / name).read_bytes()
            subset = [r for r in entries if r["seed"] == seed]
            assert len(subset) == 14 and {(r["file"], r["sha256"]) for r in subset} == {
                (name, sha256(actors).hexdigest())
            }
            yield "runtime/academy/graduates/" + name, actors, False
    for name in ("ages", "rematch", "remix"):
        ticket = HERE / "tickets" / (name + ".json")
        record = ticket.parent / "receipts" / ticket.name
        doc = json.loads(record.read_bytes())
        assert not doc["events"]
        assert all(doc["ticket"][k] == v for k, v in json.loads(ticket.read_bytes()).items())
        for item in (ticket, record):
            yield "runtime/academy/" + item.relative_to(HERE).as_posix(), item.read_bytes(), False


def pack(stream, release, revision, with_students, screening):
    commit = (
        git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .strip()
        .decode("ascii")
    )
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

    with ZipFile(stream, "w") as z:
        for record in runtime(commit):
            output(*record)
        if release or with_students or screening:
            for record in practice(bool(release) or screening, screening):
                output(*record)
        if screening:
            for record in screenings(commit):
                output(*record)
        if release:
            for record in exhibition(release):
                output(*record)
        text = "".join(f"{h}  {k}\n" for k, h in sorted(receipts.items()))
        output("CHECKSUMS", text.encode(), False)
    with ZipFile(stream) as z:
        assert len(z.infolist()) == len(receipts)
        for name, h in receipts.items():
            assert sha256(z.read("Olympics/" + name)).hexdigest() == h
    return len(receipts)


def build(path, release, revision, with_students=False, screening=False):
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled when checking a release")
    if path.exists():
        raise FileExistsError(f"Choose an unused package name, {path} exists")
    # A missing or invalid input should leave no half-built archive for the lecturer.
    with TemporaryFile(dir=path.parent) as stream:
        count = pack(stream, release, revision, with_students, screening)
        stream.seek(0)
        with path.open("xb") as out:
            shutil.copyfileobj(stream, out)
    print(count, "files", path.stat().st_size, "bytes", sha256(path.read_bytes()).hexdigest())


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
    mode.add_argument(
        "--screening",
        action="store_true",
        help="Add all five 720p films, both live modes, the study and recorded Arena from Git",
    )
    mode.add_argument(
        "--with-students", action="store_true", help="Add 63 students, tickets and their replay page"
    )
    options = parser.parse_args()
    build(options.file, options.release, options.live_ref, options.with_students, options.screening)
