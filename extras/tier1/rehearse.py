"""Keep the two-speaker rehearsal script synchronized with the offline theatre."""
import argparse
from html import unescape
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[2]/"docs/tier1"


def script():
    home = (HERE/"OPEN.html").read_text()
    cues = re.findall(r'<section ([^>]+)>(.*?)</section>', home, re.S)
    segments, previous, film_time = [], -1, 0.
    for i, (attrs, part) in enumerate(cues):
        data = dict(re.findall(r'data-([a-z]+)="([^"]*)"', attrs))
        line = re.search(r"<template>(.*?)</template>", part)[1]
        if not i:
            continue
        stamp = data["at"]
        m, s = map(int, stamp.split(":"))
        assert previous < m*60+s < 570
        previous = m*60+s
        title = re.search(r"<h2>(.*?)</h2>",part)[1].replace("<br>"," ")
        film=""
        if "film" in data:
            seconds=float(data["cut"])
            film_time += seconds
            film=f'<div class="film">Play “{data["next"]}” · {seconds:g} s. Speak while the film runs.</div>'
        words = len(unescape(re.sub(r"\[.*?\]", "", line)).split())
        segments.append((words, f"""<article><header><strong>{stamp}</strong> {data['speaker']}</header>
<h2>{title}</h2>{film}<p>{line}</p></article>"""))
    assert len(segments)==15
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rehearse the Impossible Olympics</title>
<style>
*{{box-sizing:border-box}}
body{{margin:auto;max-width:52rem;color:#10243d;font:18px/1.48 Lato,Arial,sans-serif;background:#f3f6f9}}
main{{padding:1.7em;background:white}}nav{{position:sticky;top:0;color:white;background:#0a2842;padding:.65em 1.7em}}
nav a{{color:#9ceaf8;margin-right:1rem}}article{{padding:1.3em 0 .8em;border-top:2px solid #c8d7e3;break-inside:avoid}}
h1{{font-size:2em;line-height:1.1;margin:0 0 .6em}}h2{{font-size:1.29em;line-height:1.22;margin:.4em 0}}
header,strong{{font-weight:900}}header strong{{display:inline-block;color:#fff;background:#006c73;padding:.18em .65em;margin-right:.5em;font-variant-numeric:tabular-nums}}
.film{{color:#914314;font-weight:750}}footer{{border-top:.35em solid #006c73;padding-top:1.3em}}
@media(max-width:550px){{main,nav{{padding:1em}}body{{font-size:16px}}}}
@media print{{body{{font-size:11pt;background:white;max-width:none}}nav{{display:none}}header strong{{background:white;color:#006c73;padding:0 1em 0 0}}main{{padding:0}}a{{color:inherit}}}}
</style>
<nav><a href="OPEN.html">Classroom player</a> <a href="STUDY.html">Study guide</a> 09:45–09:55</nav>
<main><h1>The Impossible Olympics<br>Robust reinforcement learning</h1>
<p><strong>Rehearsal for 31 December.</strong> Waseem takes running and the shared methods. Doaa takes hurdles, opposition and self-distillation. Hand over at 4:35. Finish by 9:30. These speaking roles do not assign research credit.</p>
<p>About {sum(n for n,_ in segments):,} spoken words with {film_time:g} seconds of footage. Allow a show of hands for each vote. Press 1, 2 or 3 for the class prediction. Press Space to follow the gold control, which plays each excerpt and moves to the next result. Right arrow skips directly to the result. The speaker notes in the theatre are visible to the audience, so print this copy or keep it on a separate device.</p>
{"".join(q for _,q in segments)}
<footer><h2>Run-through checklist</h2>
<p>Open the local player before class. Disconnect from the network, press F, then test a complete clip in Films. M turns sound on. Escape closes the film. T pauses the rehearsal clock. Home resets the show. If playback fails, give the result in the next view. At 7:40 move to the comeback even if a vote ran long.</p>
<p>Optional live demonstration during questions. Launch the Arena from the Linux checkout before class. Pick Cat and the changing medley, ask for a law, press Space, then use the displayed intervention controls. Use the same start for the second run. A fresh key gives another exhibition, never a new data point for the study.</p>
<h2>One-minute answers</h2>
<p><b>Did it adapt?</b> The policy can respond to the current law without changing its weights. A longer race on the same law and a fixed-law control can reverse our interpretation.</p>
<p><b>Was a better jumper faster?</b> The fastest legal athlete wins that race. The study counts how often each runner completes it. Speed conditional on a finish can flatter reckless runners.</p>
<p><b>What about the other results?</b> Memory Coach kept standing on 384 of 384 checks versus 90 for Plain. It did not establish superiority over Direct or Progressive on hurdles. The pool film shows a 1.2 cm reversal on a single frame. The separate comparison across five pairs found 6.31 more metres of whole-body travel on average.</p>
<p><b>Can we call it self-distillation?</b> Yes when a student's own older policy supplies motor distributions. Using a different specialist is expert imitation. A rollback simply restores saved weights.</p>
<p>Use the <a href="STUDY.html#questions">question bank</a> for the longer answers. The course report and extended study keep historical cohorts separate.</p></footer></main></html>
"""


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    out=HERE/"REHEARSE.html"
    s=script()
    if p.parse_args().check:
        assert s==out.read_text()
    else:
        out.write_text(s)
