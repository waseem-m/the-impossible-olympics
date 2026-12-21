"""Build or verify the offline Academy screening room and its film links."""

from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil

import numpy as np

from academy.timetable import plan

HERE = Path(__file__).resolve().parent
POSTERS = (
    ("Flight_School", "Flight school", "Pilot", "Which version can stick the landing?"),
    (
        "Red_Light_Green_Light",
        "Red light, green light",
        "Same body",
        "Can a runner still stand on command?",
    ),
    ("Graduation_Day", "Graduation day", "Class exam", "Does the filmed heat tell the whole story?"),
    ("The_Lane_Swap", "The lane swap", "Live Arena", "Can changing the opponents change a run?"),
    ("The_Second_Clock", "Two clocks", "Extra", "Can a clock change a jump?"),
)
COACHES = {
    "direct": ("Direct", "Race from the first day"),
    "ramp": ("Progressive", "Raise the bars in stages"),
    "academy": ("Academy", "Learn one skill at a time"),
    "mix": ("Mixed", "Shuffle skills and races"),
    "revisit": ("Refreshers", "Return to earlier lessons"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tallies(rehearsal):
    """A classroom prediction concerns all starts, never the filmed winner."""
    if rehearsal:
        with (HERE / "evidence/pilots.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["set"] == "eval22"]
        assert len(rows) == 14 and sum(int(r["passed"]) for r in rows) == 19
        assert all(int(r["starts"]) == 24 for r in rows)
        return {a: (sum(int(r["passed"]) for r in rows if r["arm"] == a), 48) for a in COACHES}
    with np.load(HERE / "evidence/confirm.npz", allow_pickle=False) as z:
        exam = z["exam"]
        race = list(z["skills"]).index("race")
        arms = list(z["arms"])
        assert int(z["slots"]) == 384 and list(z["seeds"]) == list(range(3301, 3317))
    final = exam[(exam["unit"] == 128) & (exam["skill"] == race)]
    results = {}
    for name in COACHES:
        group = final[final["arm"] == arms.index(name)]
        assert len(group) == 16 * 96
        for seed in range(3301, 3317):
            assert np.array_equal(group["key"][group["seed"] == seed], np.arange(330000, 330096))
        results[name] = (int(group["success"].sum()), len(group))
    return results


def ticket(mark, student, result):
    """Exact timetable order. Each segment is one practice unit."""
    rows = plan(mark, student)
    label, pitch = COACHES[mark]
    n = Counter(rows)["race"]
    assert len(rows) == 128 and n == (128 if mark == "direct" else 64)
    bars = "".join(
        f'<rect x="{i}" y="0" width="1" height="1"/>' for i, task in enumerate(rows) if task == "race"
    )
    place = list(COACHES).index(mark) + 1
    passed, total = result
    assert 0 <= passed <= total
    frac = passed / total
    return f"""<label><input type="radio" name="coach" value="{label}">
<span class="runner"><span class="key">{place}</span><b>{label}</b>
<span class="hint">{pitch}</span>
<span class="score">{passed:,} / {total:,} &nbsp; · &nbsp; {frac:.1%}</span>
<svg class="hint" viewBox="0 0 128 1" preserveAspectRatio="none" role="img"
 aria-label="{n} of 128 units on the full race">{bars}</svg>
<svg class="score" viewBox="0 0 {total} 1" preserveAspectRatio="none" aria-hidden="true">
<rect width="{passed}" height="1"/></svg></span></label>"""


def screening(index, folder, masters):
    name, title, subtitle, question = POSTERS[index]
    path = folder / f"{name}.mp4"
    source = HERE / "films"
    ref = json.loads((source / f"{name}.json").read_text())
    copy = json.loads((source / f"{name}-copy.json").read_text())
    assert ref["name"] == name and ref["fps"] == 50
    assert ref["sha256"] == copy["master_sha256"] and ref["frames"] == copy["frames"]
    assert sha(path) == (ref["sha256"] if masters else copy["copy_sha256"])
    duration = ref["frames"] / 50
    key = ("./" if masters else "../films/") + path.name
    return dict(
        src=key,
        number=index + 1,
        title=title,
        question=question,
        line=subtitle,
        time=f"{duration:.1f} s",
    )


class References(HTMLParser):
    """Every linked artifact must be available offline."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.count = 0

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        for k in ("href", "src", "data-film"):
            if k in fields:
                path = fields[k]
                assert ":" not in path and not path.startswith("/")
                assert (self.folder / path).is_file(), path
                self.count += 1


def page(destination, masters=False, rehearsal=False):
    source = destination if masters or rehearsal else HERE / "films"
    movies = [screening(i, source, masters) for i in range(1 if rehearsal else len(POSTERS))]
    if rehearsal:
        movies[0]["src"] = "./Flight_School.mp4"
    buttons = []
    for m in movies:
        on = "true" if m["number"] == 1 else "false"
        buttons.append(
            f"""<button aria-pressed="{on}" data-film="{m["src"]}" data-question="{escape(m["question"])}">
<small>0{m["number"]} &nbsp; {m["line"]} <time>{m["time"]}</time></small>
{m["title"]}</button>"""
        )
    path = "Academy_Study.pdf" if masters else "../../output/pdf/Academy_Study.pdf"
    fallback = '<a href="../arena/Arena.html">Recorded Arena</a>' if masters else ""
    html = (HERE / "theatre.html.in").read_text()
    counts = tallies(rehearsal)
    student, people, attempts = (3201, 2, 24) if rehearsal else (3301, 16, 96)
    for k, v in (
        ("DIRECTORY", "./" if masters or rehearsal else "../films/"),
        ("QUESTION", movies[0]["question"]),
        ("CHOICES", "\n".join(ticket(a, student, counts[a]) for a in COACHES)),
        ("STUDENT", str(student)),
        ("COUNT", str(people)),
        ("TRIALS", str(attempts)),
        ("BUTTONS", "\n".join(buttons)),
        ("PAPER", path),
        ("FALLBACK", fallback),
        ("TAG", "Short pilot rehearsal" if rehearsal else "Development study"),
    ):
        assert f"@{k}@" in html
        html = html.replace(f"@{k}@", v)
    if rehearsal:
        html = html[: html.index("<nav")] + html[html.index("</nav>") + 6 :]
    parser = References(destination)
    parser.feed(html)
    parser.close()
    # One button per film, two links to the current film, plus navigation.
    expected = len(movies) + 2 + (0 if rehearsal else 4 + int(masters))
    assert parser.count == expected, (parser.count, expected)
    return html


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--masters", type=Path, help="Use a separate local 1080p release directory")
    p.add_argument("--rehearsal", type=Path, help="Preview the layout with the pilot only")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.rehearsal and args.masters:
        p.error("Rehearsals use the classroom pilot")
    directory = args.rehearsal or args.masters or HERE / "classroom"
    if args.rehearsal and directory.resolve() == (HERE / "classroom").resolve():
        p.error("Do not place a rehearsal in the release")
    target = directory / "index.html"
    if args.rehearsal and not args.verify:
        directory.mkdir(parents=True, exist_ok=True)
        name = "Flight_School.mp4"
        with (HERE / "films" / name).open("rb") as src, (directory / name).open("xb") as out:
            shutil.copyfileobj(src, out)
    html = page(directory, bool(args.masters), bool(args.rehearsal))
    if args.verify:
        assert target.read_text() == html
    else:
        directory.mkdir(parents=True, exist_ok=True)
        with target.open("x") as f:
            f.write(html)
    print(target, sha(target))


if __name__ == "__main__":
    main()
