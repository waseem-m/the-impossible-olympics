"""Build the compact offline edition from the complete local research tree.

This is a packaging utility. No training or evaluation is performed here.
Run with --verify inside a checkout to test the distributed files, including
the HTML links and the seven interactive demonstrations.
"""
import argparse
import hashlib
import csv
import json
from pathlib import Path
import re
from shutil import copy2
import subprocess
from zipfile import ZipFile

from links import Local, resource

BASE = Path(__file__).resolve().parents[1]
TEMPLATES = BASE/"tools"/"edition"
PAGES = ("practice-quiz", "practice-course", "practice-late", "height",
         "swim", "progress", "weather")
CHOICE = ("cat-gauge-81001", "walk-slope-81001", "walk-shuffled-81001",
          *(f.stem for f in sorted((BASE/"player/lab").glob("*-final-81001.js"))))
INCLUDE = ("venue.css", "placement.css", "challenge.css", "courses.css",
           "late.css", "practice.css", "basin.css", "first-command.js",
           "means.js", "joints.js", "grid-data.js", "grid.js", "height.js",
           "three.js", "challenge.js", "courses.js", "seven.js", "late.js",
           "basin.js", "lanes.js", "updates.js", "practice.js", "notice.js",
           "weather.js", "lab/course.jpg", *(f"lab/{p}.js" for p in CHOICE))
SUBTREES = ("practice/late", "practice/worlds", "practice/courses", "pool")
EXCLUDED = ("player/lab/", "player/practice/", "player/pool/", "player/worlds/",
            "player/challenge/", "player/courses/", "player/late/", "player/posters/",
            "player/updates.js", "player/score-data.js", "player/programme.js", "player/means.js",
            "player/placements.js", "player/grid-data.js", "live/specialists/")
STATIC = ("courses_preview/records.csv", "late_practice/starts.csv",
          "late_practice/summary.csv")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf8")


def copy(p, target):
    assert p.is_file() and not p.is_symlink(), p
    assert not target.is_symlink(), target
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(p, target)


def copy_tree(p, target):
    assert p.is_dir(), p
    for item in sorted(p.rglob("*")):
        if item.is_file():
            assert item.suffix in (".js", ".jpg", ".png", ".json", ".csv", ".pt")
            copy(item, target/item.relative_to(p))


def page(name, final):
    s = (BASE/(name+".html")).read_text()
    if not final:
        s = re.sub(r'<a href="scorebook.html">.+?</a>', '', s)
    s = re.sub(r'<a href="START_HERE.html(#race-\w+)">(.+?)</a>', r'<a href="videos.html\1">\2</a>' if final else '', s)
    s = s.replace('href="START_HERE.html"', 'href="index.html"')
    s = s.replace('href="challenge.html"', 'href="practice-quiz.html"')
    s = re.sub(r'>(Films|Cinema)</a>', '>Field lab</a>', s)
    s = s.replace('href="design/', 'href="../extras/design/')
    s = re.sub(r' The (?:films|videos)[^<]*\.</noscript>', '</noscript>', s)
    if name == "height":
        def keep(match):
            return match[0] if match[1] in CHOICE else ""
        s = re.sub(r'<option value="((?:cat|place|walk)-[^"]+)">.+?</option>\n', keep, s)
        s = re.sub(r'<script src="player/lab/([^"]+)\.js"></script>\n', keep, s)
        s = re.sub(r'<script src="player/placement[s-][^"]*"></script>\n', '', s)
        s = re.sub(r'<section class="study" id="positions".*?</section>\n', '', s, flags=re.S)
        s = re.sub(r'<p>Choose one of the first three replays.*?</p>\n', '', s)
        s = s.replace("Adjustable run-up", "Height practice")
        s = re.sub(r'The two example types are [^.]*\.', 'These examples all use start 81001.', s)
    if name == "swim" and not final:
        s = re.sub(r'See the <a href="results/checks/discount/pairs.csv">.*? and <a',
                   'See the <a', s)
    if name == "weather" and not final:
        s = s.replace('src="player/worlds/', 'src="player/practice/worlds/')
        s = s.replace('Development exhibition on start 81001.', 'Practice preview on development start 81001.')
    return s


def demo(root, final):
    out = root/"demo"
    home = (TEMPLATES/"index.html").read_text()
    if final:
        home = home.replace('<!-- supplement -->', '<a href="scorebook.html">Scorebook</a><a href="../extras/output/pdf/Specialist_Events.pdf">Specialists</a>')
        from edition.results import install
        install(out)
        copy_tree(BASE/"player/worlds",out/"player/worlds")
    write(out/"index.html", home)
    copy(BASE/"films/stills/height-shuffled-81001-0636.jpg", out/"biped.jpg")
    for name in PAGES:
        write(out/(name+".html"), page(name, final))
    for name in INCLUDE:
        path = out/"player"/name
        copy(BASE/"player"/name, path)
        if name == "venue.css":
            write(path, path.read_text().replace("../stadium/", "../../extras/stadium/"))
        if name == "challenge.css":
            write(path, path.read_text().replace('url("challenge/', 'url("practice/challenge/'))
    for name in SUBTREES:
        copy_tree(BASE/"player"/name, out/"player"/name)
    copy_tree(BASE/"results/checks/compact/challenge", out/"player/practice/challenge")
    for name in STATIC + (("discount/pairs.csv",) if final else ()):
        copy(BASE/"results/checks"/name, out/"results/checks"/name)


def fixtures(out):
    """Distribute small regression fixtures outside the research output path."""
    folder = BASE/"results"
    for run in ("noise/moonLow", "noise/iceWide", "balance/leg", "physics8/medley",
                "adaptive1/jump", "flying/gauge", "flight/focus"):
        copy(folder/run/"config.json", out/run/"config.json")
    for name in ("adaptive1/jump/1280.pt", "physics8/medley/128.pt", "starts/step/manifest.json",
                 "starts/step/setup.json", "starts/step/states.npz"):
        copy(folder/name, out/name)
    for i in range(5):
        for name in ("root", "velocity"):
            for run in ((f"swim2/{name}{i}" if i else "swim1/"+name), f"swim3/{name}{i}"):
                copy(folder/run/"first.json", out/run/"first.json")
    # Keep the two unrounded arrays used by the geometry check exactly as
    # stored, including every substep. No other state or actions are needed.
    for task, name in (("cat", "gauge-check"), ("walk", "slope1")):
        src, target = folder/"examples"/name, out/"examples"/name
        target.mkdir(exist_ok=True, parents=True)
        with (src/"branches.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["key"] == "81001"]
        assert len(rows) == 10
        with (target/"branches.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            npz = f'{task}-81001-{row["branch"]}.npz'
            with ZipFile(src/npz) as inp, ZipFile(target/npz, "w") as z:
                for array in ("q.npy", "gap.npy"):
                    z.writestr(inp.getinfo(array), inp.read(array))
    write(out/"README.md", """These development-only samples make the unit tests independent of the results archive.
The two policy files come from the early hurdle and medley pilots. The swimming
files contain first-rollout hashes. The landing states are for testing the reset.
The pose tests use the two original NumPy arrays for positions and gaps from
each of ten branches on start 81001 for each body. Test-only path selection
is in the adjacent evidence.py. No training or competition uses this folder.
""")


def screening(root):
    from double_bill import OLD, EXPECTED
    folder = BASE/"tmp/screening"
    data = json.loads((folder/"screening.json").read_text())
    assert data["original"] == EXPECTED
    assert list(data["films"]) == OLD
    paths = []
    def deliver(source, target):
        copy(source, root/"finals"/target)
        paths.append(root/"finals"/target)
    deliver(TEMPLATES/"screening.md", "SCREENING.md")
    deliver(folder/"Presenter.pdf", "classroom/Presenter.pdf")
    for name, info in data["films"].items():
        source = folder/(name+".mp4")
        assert digest(source) == info["copy_sha256"] and source.stat().st_size == info["bytes"]
        deliver(source, "stadium/video/"+source.name)
    deliver(folder/"screening.json", "stadium/video/screening.json")
    for path in sorted((folder/"generated").glob("*/*")):
        assert path.suffix in (".svg", ".png", ".html", ".csv"), path
        deliver(path, path.relative_to(folder))
    return paths


def playback(root, decode):
    home = root/"finals"
    files = home/"stadium/video"
    data = json.loads((files/"screening.json").read_text())
    assert len(data["films"]) == 14
    clips = root/"demo/films"
    samples = json.loads((clips/"copies.json").read_text())
    from edition.films import FIRST, GAMES
    assert set(samples) in (set(FIRST),set(FIRST + GAMES))
    assert not set(samples).intersection(data["films"])
    for key, info in {**data["films"], **samples}.items():
        film = (clips if key in samples else files)/(key+".mp4")
        if key in samples:
            recorded = json.loads(film.with_suffix(".json").read_text())
            assert info["master_sha256"] == recorded["sha256"] and info["frames"] == recorded["frames"]
        assert digest(film) == info["copy_sha256"] and film.stat().st_size == info["bytes"]
        if decode:
            from screening_copy import media, radio
            v, sound = media(film)
            assert v["width"] == data["width"] and v["height"] == data["height"]
            assert int(v["nb_frames"]) == info["frames"] and float(v["duration"]) == info["seconds"]
            assert radio(film) == info["audio_sha256"]
            subprocess.run(["ffmpeg","-v","error","-xerror","-nostdin","-threads","2",
                            "-i",film,"-f","null","-"],check=True)
    gallery = home/"generated/figures/index.html"
    data = Local()
    data.feed(gallery.read_text())
    for url in data.refs:
        if url.startswith("#"):
            assert url[1:] in data.ids
        else:
            assert resource(gallery,url,root).is_file()
    print("Verified all 14 original chapters,", len(samples), "specialist films and", len(data.refs), "published gallery links.")


def build(dest, final):
    assert dest.resolve() not in (BASE, BASE.parent), "Choose a separate source checkout"
    assert (dest/"finals/source.sha256").is_file(), "Extract the running study source first"
    assert (dest/"finals/report/Impossible_Olympics.pdf").is_file()
    main = subprocess.check_output(["git", "ls-files", "-z"], cwd=BASE).decode().rstrip("\0")
    for p in main.split("\0"):
        if p.startswith(EXCLUDED) or p.endswith((".mp4", ".zip", ".bundle")):
            continue
        assert not p.startswith(("logs/", "tmp/", ".env", "results/", "films/"))
        copy(BASE/p, dest/"extras"/p)
    for source, target in (("attributes", ".gitattributes"), ("ignore", ".gitignore"),
                           ("README.md", "README.md")):
        copy(TEMPLATES/source, dest/target)
    if final:
        copy(TEMPLATES/"source.md", dest/"extras/README.md")
    else:
        write(dest/"extras/README.md", "See the [field lab](../demo/index.html), "
              "[films](../demo/videos.html) and [methods](METHODS.md).\n")
    demo(dest, final)
    from edition.films import install
    install(dest/"demo", final)
    fixtures(dest/"extras/tests/fixtures")
    if final:
        copy_tree(BASE/"live/specialists", dest/"extras/live/specialists")
        copy(BASE/"output/pdf/Specialist_Events.pdf", dest/"extras/output/pdf/Specialist_Events.pdf")
        for name in ("training.json", "cost.csv"):
            copy(BASE/"results/ledger"/name, dest/"extras/results/ledger"/name)
        for rel in ("checks/screens/summary.csv", "checks/screens/manifest.json",
                    "checks/clearance/sensitivity.csv", "checks/clearance/films.csv", "checks/clearance/sources.json",
                    "selection/shortlist/rank.csv", "selection/shortlist/lineup.json",
                    "selection/shortlist/candidate_plan.json", "selection/pool/summary.csv"):
            copy(BASE/"results"/rel, dest/"extras/results"/rel)
        for file in sorted((BASE/"results/analysis").glob("*")):
            if file.suffix in (".csv", ".json", ".md") and file.stat().st_size < 1_800_000:
                copy(file, dest/"extras/results/analysis"/file.name)
    from edition.watch import write as watch
    landing = watch(dest, compact=True, final=final)
    entries = [f"{digest(landing)}  WATCH.html\n"]
    for p in screening(dest):
        entries.append(f"{digest(p)}  {p.relative_to(dest).as_posix()}\n")
    for file in sorted((dest/"finals/live/roster").glob("*")) + [dest/"finals/report/Impossible_Olympics.pdf"]:
        entries.append(f"{digest(file)}  {file.relative_to(dest).as_posix()}\n")
    for child in ("demo", "extras"):
        for p in sorted((dest/child).rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(dest)
            if set(rel.parts) & {"__pycache__", ".mpl", ".pytest_cache", "logs", "tmp"}:
                continue
            assert p.stat().st_size < 8_000_000 and not p.is_symlink(), p
            entries.append(f"{digest(p)}  {rel.as_posix()}\n")
    write(dest/"edition.sha256", "".join(entries))
    print(f"Recorded {len(entries)} extension and replay file hashes")
    links(dest)


def links(root):
    checked = 0
    pages = sorted((root/"demo").glob("*.html"))
    assert len(pages) == len(PAGES)+2+int((root/"demo/scorebook.html").exists())
    def check(p, url):
        nonlocal checked
        item = resource(p, url, root)
        if item:
            assert item.is_file(), (p, url, item)
            checked += 1
    def css(p, data):
        for url in re.findall(r"""url\(["']?([^'")]+)["']?\)""", data):
            check(p, url)
    for p in pages:
        data = Local()
        data.feed(p.read_text())
        assert len(data.ids) == len(set(data.ids)), p
        for url in data.refs:
            check(p, url)
            if "#" in url:
                if url.startswith("videos.html#"):
                    names = {k.stem for k in (root/"demo/films").glob("*.mp4")}
                    assert url.split("#",1)[1] in names, (p,url)
                else:
                    assert url.startswith("#") and url[1:] in data.ids, (p, url)
        for text in data.css:
            css(p, text)
    for p in (root/"demo/player").glob("*.css"):
        css(p, p.read_text())
    if (root/"WATCH.html").is_file():
        data = Local()
        data.feed((root/"WATCH.html").read_text())
        for url in data.refs:
            check(root/"WATCH.html", url)
    if (root/"demo/scorebook.html").is_file():
        for p in (root/"README.md", root/"extras/README.md"):
            for url in re.findall(r'\[[^\]]+\]\(([^)]+)\)', p.read_text()):
                item = resource(p, url, root, text=True)
                if item:
                    assert item.exists(), (p, url, item)
                    checked += 1
    print(f"Verified {checked} local references including {len(pages)} player pages.")


def verify(root, node=True, media=False):
    for base, manifest in ((root/"finals", "source.sha256"), (root, "edition.sha256")):
        rows = (base/manifest).read_text().splitlines()
        for row in rows:
            key, name = row.split(maxsplit=1)
            p = (base/name).resolve()
            assert p.is_relative_to(base) and digest(p) == key, name
        print(f"Verified {len(rows)} files from {manifest}.")
    links(root)
    from edition.watch import render
    assert (root/"WATCH.html").read_text()==render(root,True,(root/"demo/scorebook.html").exists())
    playback(root, media)
    if node:
        subprocess.run(["node",root/"finals/tools/chapters.cjs"],cwd=root/"finals",check=True)
        final = (root/"demo/scorebook.html").exists()
        checks = ("quiz", "course", "late", "notice", "basin", "progress", "lab", "program")
        for name in checks + (("book",) if final else ()):
            flags = ["--practice"] if name in ("quiz", "course", "late") or (name=="notice" and not final) else []
            if name in ("lab","program","book"):
                flags = ["--tour"]
            subprocess.run(["node", root/"extras/tools"/(name+"_check.js"), *flags],
                           cwd=root/"demo", check=True)
    print("Source edition complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="Separate destination, with main study installed")
    parser.add_argument("--final", action="store_true", help="Include locked specialist roster and results")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--media", action="store_true", help="Decode all screening copies with FFmpeg")
    parser.add_argument("--no-node", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Checks need Python without -O")
    if args.build:
        build(args.build.resolve(), args.final)
    if args.verify:
        verify((args.build or BASE.parent).resolve(), not args.no_node, args.media)
    if not (args.build or args.verify):
        parser.print_help()
