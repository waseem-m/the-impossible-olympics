"""Generate a portable, no-script entry point with direct file links."""
from __future__ import annotations

from argparse import ArgumentParser
import csv
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit


HOME=Path(__file__).resolve().parents[2]
CAT="height-gauge-81001"
WALK="height-shuffled-81001"
GAMES=(("race-pool","Swimming","Three strokes, one measuring point"),
       ("race-cat","Cat hurdles","Seven solid hurdles, 30–42 cm"),
       ("race-walk","Biped hurdles","Can both feet get across?"))
TESTS=(("pool-lens","The moving target","Score the same stroke two ways"),
       (CAT,"Cat jumps","One cat. Three heights. Then a lie."),
       (WALK,"Biped jumps","12, 26 and 40 cm in slow motion"),
       ("photo-review","Foot camera","Make a call on the trailing foot"),
       ("seven","Seven up","A selected run over seven high hurdles"),
       ("collision-test","Impact test","The same commands, with and without a bar"))
CHANGES=(("earth","Earth Dash"),("moon","Moon Bounce"),("ice","Butter Track"),
         ("leg","Sleepy Leg"),("mix","Medley"))
STYLE="""
body{background:radial-gradient(ellipse at 27% -10%,#193b6a 0%,#071935 48%,#06152a 85%)}
.wrap{max-width:1380px;padding-block:20px 42px}
header{display:flex;align-items:center;gap:12px 20px;flex-wrap:wrap;border-bottom:1px solid var(--edge);padding-bottom:17px}
.logo{display:flex;align-items:center;gap:15px}
.title{font-size:clamp(17px,2vw,25px);font-weight:900;font-style:italic}
header nav{display:flex;gap:18px;margin-left:auto;flex-wrap:wrap}
header a,.label a,footer a{color:var(--ice);font-weight:700}
a{text-decoration:none}
a:hover{text-decoration:underline}
.intro{display:flex;justify-content:space-between;align-items:center;margin:32px 0 25px;gap:18px;flex-wrap:wrap}
h1{font-size:clamp(31px,3.3vw,56px);letter-spacing:-.035em;line-height:1.1;font-weight:900;margin:5px 0 8px}
h2{font-weight:900;font-style:italic;font-size:clamp(20px,2.15vw,31px);margin:27px 0 14px}
p{font-size:clamp(15px,1.15vw,19px);line-height:1.42;color:#d2e4f5}
.kicker{font-weight:900;font-size:14px;letter-spacing:.13em;color:var(--gold)}
.cta{font-size:19px;display:inline-block;font-weight:900;background:var(--gold);color:#06152a;transform:skew(-13deg)}
.cta span{display:block;padding:13px 24px;transform:skew(13deg)}
.cta:hover{background:#fff;color:var(--ink)}
.clips{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:19px}
.card{overflow:hidden;border-radius:12px;background:#102949;border:1px solid #345173}
.card:hover,.card:focus-within{border-color:var(--ice)}
.card>a{display:block;position:relative;color:white}
.card a:focus-visible{outline:4px solid var(--gold);outline-offset:-4px}
.card img{display:block;aspect-ratio:16/9;width:100%;object-fit:cover}
.play,.time{background:#051732e6;position:absolute;border-radius:5px;font-weight:900;bottom:9px}
.play{left:10px;padding:5px 11px;font-size:15px;color:#fff}
.play b{color:var(--gold);margin-right:6px}
.time{right:10px;padding:5px 9px;color:white;font-size:15px}
.label{padding:15px 17px 17px}
.label>div{display:flex;justify-content:space-between;gap:4px 16px;align-items:center;flex-wrap:wrap}
.label strong{font-size:clamp(19px,1.65vw,25px);font-weight:900;font-style:italic}
.label p{margin-top:6px;font-size:16px}
.label a{font-size:15px}
.sample{display:block;margin-top:12px;border-top:1px solid var(--edge);padding-top:11px;line-height:1.5;color:#fff;font-size:15px}
.sample strong{font-size:12px;font-style:normal;letter-spacing:.08em;color:var(--gold);display:block}
.sample a{display:inline-block;margin-top:2px}
.worlds{display:flex;flex-wrap:wrap;gap:8px 12px}
.worlds a{display:inline-block;font-weight:900;padding:10px 18px;background:#153356;border:1px solid #355884;border-radius:7px;color:white}
.worlds a span{color:var(--gold);padding-right:8px}
footer{display:flex;justify-content:space-between;gap:18px 36px;flex-wrap:wrap;border-top:1px solid var(--edge);font-size:15px;color:#adc8e4;margin-top:28px;padding-top:22px}
@media(max-width:980px){.clips{grid-template-columns:repeat(2,minmax(0,1fr))}header nav{margin-left:0}.label{padding:12px}}
@media(max-width:670px){.clips{grid-template-columns:1fr}.intro{margin:20px 0}.cta{font-size:16px;margin-left:7px}.play,.time{font-size:14px}.kicker{font-size:12px}.wrap{max-width:490px}}
"""


def render(root,compact,final):
    assets="demo" if compact else "extras"
    program=(root/assets/"player/programme.js").read_text().strip()
    data={r["name"]:r for r in json.loads(program.removeprefix("window.PROGRAMME=").removesuffix(";"))}
    player=assets+("/videos.html" if compact else "/START_HERE.html")
    def evidence(key):
        if key not in {item[0] for item in GAMES}:
            return ""
        task=key.split("-",1)[1]
        base=root/"extras/results"
        path=base/"analysis/events.csv" if final else base/"comparison"/task/"summary.csv"
        if not final and (compact or not path.is_file() or not (path.parent/"checked.json").is_file()):
            return ""
        label="lane2" if task=="pool" else "race"
        level="" if task=="pool" else "high"
        with path.open(newline="") as f:
            row,=[r for r in csv.DictReader(f) if r["task"]==task and r["level"]==level and r["label"]==label]
        race=json.loads((root/assets/data[key]["details"]).read_text())["data"]["results"]
        athlete,=[r["athlete"] for r in race if r["source"]==row["source"]]
        n=int(row["n"])
        assert n==100
        if task=="pool":
            result=f"{athlete} averaged {float(row['metres']):.2f} m in 20 s."
        else:
            clear=round(n*float(row["all_jumps"]))
            result=f"{athlete} cleared all seven and finished {clear}/{n} times."
            sensitivity=base/"checks/clearance/sensitivity.csv"
            if final or sensitivity.is_file():
                with sensitivity.open(newline="") as f:
                    check,=[r for r in csv.DictReader(f) if r["task"]==task and r["label"]==label]
                assert check["source"]==row["source"] and int(check["all_seven"])==clear
                if int(check["also_separated"]) < clear:
                    result+=f' {check["also_separated"]}/{n} also passed a check between physics steps.'
        href=assets+f"/scorebook.html?event={task}&amp;policy={label}"
        if level:
            href+="&amp;level="+level
        detail=f'<br><a href="{href}">Compare every start ↗</a>' if final else ""
        return f'<div class="sample"><strong>{n} SEPARATE STARTS</strong>{escape(result)}{detail}</div>'
    def card(key,name,note):
        row=data[key]
        seconds=round(row["seconds"])
        return f"""<article class="card"><a href="{assets}/{row['mp4']}" aria-label="Play {escape(name)} MP4">
<img alt="" src="{assets}/{row['art']}" width="1920" height="1080" style="height:auto">
<span class="play"><b>▶</b> MP4</span><span class="time">{seconds//60}:{seconds%60:02d}</span></a>
<div class="label"><div><strong>{escape(name)}</strong><a href="{player}#{key}" aria-label="{escape(name)} in the player">In player ↗</a></div>
<p>{escape(note)}</p>{evidence(key)}</div></article>"""
    races_ready=final or all(key in data for key,_,_ in GAMES)
    first=GAMES if races_ready else [GAMES[0],TESTS[1],TESTS[2]]
    rest=TESTS if races_ready else [TESTS[0],*TESTS[3:]]
    if "gauge-jumps" in data and "leap-jumps" in data:
        rest=[TESTS[0],
              ("gauge-jumps","Gauge · Cat","The selected height specialist at 12, 26 and 40 cm"),
              ("leap-jumps","Leap · Biped","Same runner, three readings, then one tall bar"),
              TESTS[3],TESTS[1],TESTS[2],
              ("one-centimetre","One centimetre","The same take-off facing 41 and 42 cm"),
              TESTS[4],TESTS[5]]
    def row(items):
        return '<div class="clips">'+''.join(card(*item) for item in items)+'</div>'
    def link(href,title):
        return f'<a href="{href}">{title}</a>'
    full=final and not compact
    show="extras/release/show/Olympics/classroom/index.html" if full else "finals/classroom/index.html"
    top=[link(player,"All films"),link(assets+"/swim.html","Swim lab"),
         link(assets+"/height.html","Height lab"),link(show,"Classroom show" if full else "Original five events")]
    if final:
        top.insert(3,link(assets+"/scorebook.html","Results"))
    reel=root/"extras/films/Extra_Events.mp4"
    complete=full or (not compact and reel.is_file() and reel.with_suffix(".json").is_file())
    action="extras/films/Extra_Events.mp4" if complete else player
    label="Play all eight events" if complete else "Open the player"
    worlds=""
    if final or all("race-"+k in data for k,s in CHANGES):
        worlds='<h2>Biped running under changing physics</h2><div class="worlds">'
        for k,s in CHANGES:
            worlds+=link(assets+"/films/race-"+k+".mp4",'<span>▶</span>'+s)
        worlds+="</div>"
    close=""
    if "one-centimetre" in data:
        close='<div class="worlds" style="margin-top:16px">'+link(
            assets+"/films/one-centimetre.mp4",'<span>▶</span> One centimetre &nbsp; / &nbsp; 41 vs 42 cm')
        close+=link(assets+"/height.html?start=walk-shuffled-81001&amp;mode=sensor&amp;cm=42&amp;at=impact",
                    "Inspect the contact")
        if "Classroom_90" in data:
            close+=link(assets+"/films/Classroom_90.mp4",'<span>▶</span> 90-second height test')
        for key,caption in (("steps-cat","Cat hurdles up close"),("steps-walk","Biped hurdles up close")):
            if key in data:
                close+=link(assets+"/films/"+key+".mp4",'<span>▶</span> '+caption)
        close+="</div>"
    if not compact and (root/"extras/films/Height_Test.json").exists():
        close+='<div class="worlds" style="margin-top:10px">'+link(
            assets+"/films/Height_Test.mp4",'<span>▶</span> The full height experiment &nbsp; / &nbsp; 6:45')+"</div>"
    report=link("extras/output/pdf/Specialist_Events.pdf","Specialist report") if final else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Impossible Olympics · Watch</title>
<link rel="stylesheet" href="{assets}/player/venue.css"><style>{STYLE}</style></head>
<body><main class="wrap">
<header><div class="logo"><div class="stripes" aria-hidden="true"><i></i><i></i><i></i></div>
<div class="title">THE IMPOSSIBLE OLYMPICS</div></div><nav>{''.join(top)}</nav></header>
<div class="intro"><div><div class="kicker">DEVELOPMENT EXHIBITION &nbsp; / &nbsp; {'720' if compact else '1080'}P &nbsp; / &nbsp; 50 FPS</div>
<h1>Swimming &amp; hurdles</h1>
<p>The races share start 81001. Click a picture to play, or choose <b>In player</b> for the audience question and result.</p></div>
<a href="{action}" class="cta"><span>▶ &nbsp; {label}</span></a></div>
{row(first)}
{close}
{worlds}
<h2>Look closer</h2>
{row(rest)}
<footer><span>Simulated in MuJoCo &nbsp; · &nbsp; Frozen development policies &nbsp; · &nbsp; Individual films show selected starts</span>
{report}<a href="finals/report/Impossible_Olympics.pdf">Original study</a></footer>
</main></body></html>
"""


def write(root,*,compact,final):
    body=render(root,compact,final)
    class Check(HTMLParser):
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            for key in ("href","src"):
                if key in attrs:
                    url=urlsplit(attrs[key])
                    assert not url.netloc and not url.scheme
                    p=(root/url.path).resolve()
                    assert p.is_relative_to(root.resolve()) and p.is_file(),p
    Check().feed(body)
    index=root/"WATCH.html"
    if index.exists() and "<title>The Impossible Olympics · Watch</title>" not in index.read_text():
        raise FileExistsError(index)
    index.write_text(body)
    return index


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--final",action="store_true")
    print(write(HOME.parent,compact=False,final=p.parse_args().final))
