"""Package every displayed start in the offline scorebook without duplicating the CSV files."""
import json
from pathlib import Path
from shutil import copy2

BASE = Path(__file__).resolve().parents[2]
HEADER = "window.BOOK="
READER = """
for(const card of Object.values(window.BOOK.cards)){
  for(const lane of Object.values(card.lanes)){
    lane.runs=lane.runs.map(row=>Object.fromEntries(card.fields.map((key,i)=>[key,row[i]])));
  }
  delete card.fields;
}
"""


def write(book, target):
    source = book.read_text().strip()
    assert source.startswith(HEADER)
    data = json.loads(source[len(HEADER):].removesuffix(";"))
    data["compact"] = True
    for card in data["cards"].values():
        first = next(iter(card["lanes"].values()))
        fields = list(first["runs"][0])
        card["fields"] = fields
        for lane in card["lanes"].values():
            assert all(list(r)==fields for r in lane["runs"])
            lane["runs"] = [list(r.values()) for r in lane["runs"]]
    obj = json.dumps(data, separators=(",",":"), allow_nan=False)
    target.write_text(HEADER + obj + ";" + READER)


def install(target, book=BASE/"player/score-data.js"):
    out = target/"player"
    out.mkdir(parents=True,exist_ok=True)
    for f in ("book.js","book.css"):
        copy2(BASE/"player"/f, out/f)
    write(book, out/"score-data.js")
    s = (BASE/"scorebook.html").read_text()
    for a,b in (
        ('href="START_HERE.html"', 'href="videos.html"'),
        ('href="challenge.html"', 'href="practice-quiz.html"'),
        ('href="output/', 'href="../extras/output/'),
        ('href="results/"', 'href="../extras/results/analysis/events.csv"'),
        ('href="results/analysis/"', 'href="../extras/results/analysis/paired.csv"'),
        ('href="METHODS.md"', 'href="../extras/METHODS.md"'),
        ('href="design/', 'href="../extras/design/'),
        ('Open the summary CSV files in results/comparison', 'Open the summary CSV files in extras/results/analysis'),
        ('<p class="source">Development comparison', '<p class="source">Policy CSV exports the displayed controller’s results to seven decimal places. The complete measurement archive retains the unrounded scores.</p>\n<p class="source">Development comparison')
    ):
        assert a in s, a
        s = s.replace(a,b)
    (target/"scorebook.html").write_text(s)
