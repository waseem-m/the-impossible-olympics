"""Assemble the offline 15-minute programme from immutable, public-to-the-repo material.

The only inputs are the named Git objects. Never open a private archive, experiment
directory, current working copy of the player, or network resource during the build.
Run with Python 3.10+, git, FFmpeg, ffprobe and Pandoc. Rehearsal also uses Chrome.
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo
import hashlib
import json
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
THEATRE = "994e7443639db2e5754296dcd52d94d52110a7f3"
PRINT = "a4abaabb81eea8f808737ebe48c01f2463e7a330"
AUDIT = "80b980a949b10a01e5508b3ddc0ad77718ad6c34"
RIVAL = "4d40da1552f8ee99976be9ea8ee2032a421149f2"
REVISIONS = {
    "surprise": "a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b",
    "teacher": "e457c87c577d5c03bb50250a811eb1dededa167c",
    "choices": "99ebd2b4b6393c9213b2bdd5d8b73d9782f87204",
    "cues": "f7c870ec91517fe87439d0573e7992e3d94ca66a",
}


def blob(commit, path):
    return subprocess.check_output(["git", "cat-file", "blob", commit + ":" + path], cwd=HERE)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def notes(out):
    """Keep the printed evidence cutoff separate from the later audit."""
    for slug in ("memory", "selection", "recovery"):
        name = f"figures/{slug}.png"
        put(out / name, blob(AUDIT, "extras/standard/" + name))
    put(out / "board.csv", blob(AUDIT, "extras/standard/evidence/tables/board.csv"))
    for name in ("TALK", "AUDIT"):
        source = blob(AUDIT, f"extras/standard/{name}.md").decode()
        local = {
            "TALK.md": "TALK.html",
            "AUDIT.md": "AUDIT.html",
            "evidence/tables/board.csv": "board.csv",
            "/docs/rl-study/README.md": "Study.pdf",
            "/docs/rl-study/curves.md#cat-algorithm-comparison": "Study.pdf#page=77",
            "/docs/rl-study/results.md#timing-and-defence": "Study.pdf#page=28",
            "/extras/memory/RESULTS.md": "Study.pdf#page=27",
            "/extras/cues/COHORT.md": "Study.pdf#page=35",
            "/extras/surprise/README.md": "Study.pdf#page=29",
            "/extras/surprise/films/The_Blind_Medley.mp4": "films/The_Blind_Medley.mp4",
        }

        def dest(m):
            target = m[1]
            for suffix, path in local.items():
                if target == suffix or suffix.startswith("/") and target.endswith(suffix):
                    return "](" + path + ")"
            if target.startswith(("#", "figures/", "https://")):
                return m[0]
            return (
                "](https://github.com/waseem-m/the-impossible-olympics/blob/"
                + AUDIT
                + "/extras/standard/"
                + target
                + ")"
            )

        source = re.sub(r"\]\(([^)\s]+)\)", dest, source)
        source = (
            "[Return to the films](OPEN.html) · The films, figures and reports work offline. Detailed source links require repository access.\n\n"
            + source
        )
        rendered = subprocess.check_output(
            [
                "pandoc",
                "-f",
                "gfm",
                "-t",
                "html5",
                "--standalone",
                "--metadata",
                "pagetitle=The Impossible Olympics · " + name,
            ],
            input=source.encode(),
        )
        put(out / (name + ".html"), rendered)


def assemble(out, build, catalogue):
    put(out / "Study.pdf", blob(PRINT, "docs/rl-study/The_Impossible_Olympics_v1.1.pdf"))
    put(out / "Timing.html", blob(RIVAL, "extras/rival/booth/Timing_Challenge.html"))
    last = blob(REVISIONS["choices"], "extras/choices/The_Last_Call.html")
    assert last.count(b'href="README.md"') == 1
    put(out / "Transfer.html", last.replace(b'href="README.md"', b'href="Study.pdf#page=29"'))
    notes(out)
    tokens = {}
    for font in ("Regular", "Black", "BlackItalic", "OFL"):
        path = "stadium/fonts/" + ("OFL.txt" if font == "OFL" else f"Lato-{font}.ttf")
        put(out / path, blob(THEATRE, "extras/" + path))
        if font != "OFL":
            tokens[font] = path

    old = {s.film: s for s in catalogue.PROGRAM}
    medley = catalogue.Story(
        "The opening race",
        "surprise",
        "The_Blind_Medley",
        "The Blind Medley",
        "Preassigned start",
        260,
        "Who stays upright longest on this start?",
        ("Orange · Dark", "Purple · Student", "Cyan · Informed"),
        1,
        "The student outlasts both versions of its teacher.",
        "On 32 medleys the student stayed up 17 times. The matched PPO learner, off screen, fell every time. "
        "Across all four changing events the student gave up 1.10 m on average against PPO. "
        "It was already moving more cautiously before the change.",
        "README.md",
        "Two practices • one parent",
    )
    comeback = replace(
        old["The_Comeback"],
        detail="This is the original two-course test. All eight practices share one parent. "
        "On three new courses, copying scored 83.90%, ordinary KL 84.03% and PPD 83.77%. "
        "Simply rolling back to the earlier policy scored 84.38% without extra training.",
    )
    cue = replace(
        old["The_Invisible_Hurdle"],
        detail="This selected runner cleared 74 of 96 hurdle races. The clock alone could not rescue it. "
        "With the short clock and virtual cues it stayed up for all eight seconds in 16 of 24 attempts. "
        "Across 112 graduates the same cues helped 24 reach 16 m more often and hurt 45.",
    )
    programme = [(medley, 29), (comeback, 26), (old["The_Rival_Rewinds"], 28), (cue, 35)]
    films = []
    for story, page in programme:
        commit = REVISIONS[story.folder]
        stem = story.film
        for ext in (".mp4", ".json", "-copy.json"):
            path = f"films/{stem}{ext}"
            put(out / path, blob(commit, f"extras/{story.folder}/{path}"))
        movie = out / "films" / (stem + ".mp4")
        verified = build.check(movie)
        assert (
            0 < story.poster < verified["frames"] and 0 <= story.correct < len(story.options) <= 4
        )
        films.append(
            dict(
                asdict(story),
                **verified,
                src=movie.relative_to(out).as_posix(),
                image=build.picture(movie, story.poster),
                proof=f"Study.pdf#page={page}",
            )
        )
    tokens["PROGRAM"] = build.encode(films)
    tokens["MORE"] = build.encode(
        {"Timing challenge": "Timing.html", "Transfer": "Transfer.html", "Talk notes": "TALK.html"}
    )
    html = blob(THEATRE, "extras/theatre/player.html.in").decode()
    for key, value in tokens.items():
        marker = "@@" + key + "@@"
        assert html.count(marker) == 1
        html = html.replace(marker, value)
    assert "@@" not in html and "https://" not in html
    put(out / "OPEN.html", html.encode())
    sources = {"theatre": THEATRE, "report": PRINT, "audit": AUDIT, "rival": RIVAL, **REVISIONS}
    put(out / "Sources.json", (json.dumps(sources, indent=2, sort_keys=True) + "\n").encode())
    print("Screening", len(films), "films", round(sum(f["seconds"] for f in films), 2), "seconds")


def verify(out):
    for path in out.glob("*.html"):
        for uri in re.findall(r'(?:href|src)="([^"]+)"', path.read_text()):
            target = uri.split("#")[0]
            if target and not target.startswith(("data:", "https://")):
                assert (out / target).is_file(), (path, target)
    digests = []
    for p in sorted(out.rglob("*")):
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            digests.append(digest + "  " + p.relative_to(out).as_posix() + "\n")
    put(out / "SHA256SUMS", "".join(digests).encode())


def pack(out, archive):
    with ZipFile(archive, "x") as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                entry = ZipInfo(
                    out.name + "/" + path.relative_to(out).as_posix(),
                    date_time=(2026, 12, 23, 0, 0, 0),
                )
                entry.external_attr = 0o100644 << 16
                entry.compress_type = ZIP_STORED
                z.writestr(entry, path.read_bytes())
    with ZipFile(archive) as z:
        for entry in z.namelist():
            assert z.read(entry) == (out.parent / entry).read_bytes()


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="A new directory. Its sibling .zip must also be new."
    )
    parser.add_argument(
        "--rehearse", action="store_true", help="Test the local page in an isolated Chrome profile"
    )
    args = parser.parse_args()
    out = args.output.absolute()
    archive = out.with_name(out.name + ".zip")
    if out.exists() or out.is_symlink() or archive.exists() or archive.is_symlink():
        raise FileExistsError("Choose an unused output path")
    with TemporaryDirectory() as tmp:
        for name in ("__init__", "build", "catalogue", "rehearse"):
            path = "theatre/" + name + ".py"
            put(Path(tmp) / path, blob(THEATRE, "extras/" + path))
        sys.path.insert(0, tmp)
        from theatre import build, catalogue, rehearse

        assert Path(build.__file__).parent == Path(tmp) / "theatre"
        assemble(out, build, catalogue)
        verify(out)
        if args.rehearse:
            for size in ((1440, 900), (1280, 720), (390, 844)):
                rehearse.run(out / "OPEN.html", *size)
        pack(out, archive)
        print("Verified", archive, archive.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
