"""Package a small self-contained development screening room for GitHub."""
import argparse
from pathlib import Path
import json
import re
from shutil import copy2

HOME = Path(__file__).resolve().parents[2]
FIRST = ("race-pool", "pool-lens", "height-gauge-81001", "height-shuffled-81001", "seven",
         "photo-review", "collision-test")
GAMES = ("race-cat", "race-walk", "race-earth", "race-moon", "race-ice", "race-leg", "race-mix", "one-centimetre", "gauge-jumps", "leap-jumps")


def prepare(dest, final=False):
    import sys
    sys.path.insert(0, str(HOME/"tools"))
    from screening_copy import transcode, sha
    dest.mkdir(exist_ok=True, parents=True)
    names = FIRST + (GAMES if final else ())
    book = {}
    for key in names:
        master = HOME/"films"/(key+".mp4")
        meta = json.loads(master.with_suffix(".json").read_text())
        assert meta["sha256"] == sha(master)
        info = transcode(master, dest/master.name)
        assert info["frames"] == meta["frames"] and meta["fps"] == 50
        book[key] = info
        print(key, info["frames"], info["bytes"], flush=True)
    (dest/"copies.json").write_text(json.dumps(book, indent=2)+"\n")


def page():
    markup = (HOME/"START_HERE.html").read_text()
    s = markup[:markup.index('<div class="under"')]
    s = re.sub(r"<nav>.*?</nav>", """<nav><a href="index.html">Field lab</a><a href="swim.html">Swim lab</a>
<a href="practice-course.html">Full hurdles</a><a href="practice-quiz.html">Call the jump</a>
<a href="../finals/classroom/index.html">Five-event show</a></nav>""", s, count=1, flags=re.S)
    s = s.replace("33 heights · 9 run-ups · Two readings", "33 heights · Two readings")
    s = s.replace('href="films/" id="direct"', 'href="films/race-pool.mp4" id="direct"')
    s = s.replace('id="data" href="results/"', 'id="data" href="films/race-pool.json"')
    s += """<footer>Development exhibition · 720p at 50 fps · Same frames and audio as the originals.
<a href="films/copies.json">Media checksums</a> · Data links describe the original full-resolution recordings.</footer>
<noscript>Open the MP4s in the films folder directly.</noscript>
</main>
<script src="player/programme.js"></script>
<script src="player/program.js"></script>
</body>
</html>
"""
    return s


def copy(p, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    copy2(p, dest)


def install(demo, final=False):
    from hashlib import sha256
    compact = HOME/"tmp/demos"
    book = json.loads((compact/"copies.json").read_text())
    assert set(book) == set(FIRST + (GAMES if final else ()))
    body = (HOME/"player/programme.js").read_text().strip()
    assert body.startswith("window.PROGRAMME=")
    menu = {r["name"]: r for r in json.loads(body.split("=",1)[1].rstrip(";"))}
    order = ("race-cat","race-walk",*FIRST,*GAMES[2:]) if final else FIRST
    rows = []
    for key in order:
        item = menu[key]
        movie = compact/(key+".mp4")
        info = book[key]
        source = HOME/"films"/(key+".json")
        assert item["mp4"] == "films/"+movie.name
        assert info["master_sha256"] == json.loads(source.read_text())["sha256"]
        assert info["copy_sha256"] == sha256(movie.read_bytes()).hexdigest()
        copy(movie, demo/item["mp4"])
        item["details"] = "films/"+source.name
        copy(source, demo/item["details"])
        copy(HOME/item["thumb"], demo/item["thumb"])
        copy(HOME/item["art"], demo/item["art"])
        if key in ("race-pool", "pool-lens"):
            item["group"] = "Swimming"
            item["short"] = "The freestyle" if key == "race-pool" else "Which point wins?"
        if key in ("gauge-jumps", "leap-jumps"):
            item["group"] = "Jumping"
        if key.startswith("height-") or key == "seven":
            item["group"] = "Jumping"
            item["short"] = {"height-gauge-81001":"Cat · Three heights",
                             "height-shuffled-81001":"Biped · Three heights",
                             "seven":"Biped · Seven high bars"}[key]
        if key in ("photo-review", "collision-test", "one-centimetre"):
            item["group"] = "Contacts"
        rows.append(item)
    copy(compact/"copies.json", demo/"films/copies.json")
    for name in ("program.css", "program.js"):
        copy(HOME/"player"/name, demo/"player"/name)
    (demo/"player/programme.js").write_text("window.PROGRAMME="+json.dumps(rows,indent=2,ensure_ascii=False)+";\n")
    body = page()
    if final:
        body = body.replace('Field lab</a>', 'Field lab</a><a href="scorebook.html">Scorebook</a>')
    (demo/"videos.html").write_text(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    prepare(HOME/"tmp/demos", p.parse_args().final)
