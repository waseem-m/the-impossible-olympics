"""Make a standalone edition from the published classroom ZIP and the extension.

This program only reads presentation resources, the published report and the
main competition MP4s from that ZIP. There are no paths to earlier raw results.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import csv
from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ZNAME="Impossible_Olympics_Classroom.zip"
EXPECTED="bfa843b3664dd62563367056e53719cfbebb7c363cef82b9a8020db0db0506b6"
ORIGINAL=ROOT.parent/"finals"/"delivery"/ZNAME
FILMS=ROOT/"films"
OLD="qualifier moon butter sleepy medley reverse ghost growth swap physics methods stride loophole rewards".split()
ART="atlas.png blitz.png jolt.png moon.jpg motor.jpg start.jpg track.jpg trio.jpg".split()
GAMES=[
    ("cat","Cat hurdles","Which is faster over seven hurdles, running straight through or waiting to jump? Count verified landings."),
    ("walk","Biped hurdles","A genuine jump must clear the whole obstacle and land upright. Watch the second foot."),
    ("pool","Freestyle","Watch the white ring and the gold cross. The score uses travel of the whole body."),
    ("earth","Biped on Earth","These bipeds have 20 seconds on a normal track."),
    ("moon","Biped on the Moon","Gravity drops to 25% from 5 to 12 seconds. Compare the landing when normal gravity returns."),
    ("ice","Biped on ice","Friction drops to 5% on both surfaces. Does the foot hold?"),
    ("leg","Biped with a weak leg","The three left motors deliver 35% of the command from 5 to 12 seconds. Watch the two seconds after restoration."),
    ("mix","Biped medley","Four equal legs. Earth, Moon, ice, Earth. Can the specialist keep its footing through the transitions?")]
OPTIONS=[
    ("gauge-jumps","Gauge reads the hurdle","Gauge clears three heights. Keep a real 40 cm hurdle in every lane. Will both lower readings cause a hit?"),
    ("leap-jumps","Leap reads the hurdle","The biped clears a 40 cm hurdle even when told 12 cm here. On 100 different starts it cleared 60 with the low reading and 100 with an accurate one."),
    ("pool-lens","Which point wins?","Freeze at one second and rescore the swimmers by the ring and the cross."),
    ("one-centimetre","One centimetre","Pause at 4.688 s on the stadium clock. The positions still match. Can the trailing foot clear both boxes?"),
    ("photo-review","You be the judge","Two bipeds read 12 cm on a 40 cm obstacle. Predict what happens to the trailing foot."),
    ("reversal","Truth or twelve?","Vote at the second race. The same policy can win on one course and lose on the next."),
    ("collision-test","Does the hurdle push back?","Hold commands fixed and compare the physical and non-colliding versions."),
    ("height-shuffled-81001","Two feet, three heights","Watch how far the lowest part of the body rises for each height."),
    ("training-room","The jump during practice","A frozen checkpoint controls every lane. Look for the moment the two responses separate."),
    ("timing","When should the foot rise?","What matters more, the peak or where it happens?"),
    ("half-metre","The half-metre challenge","Would the same jump work if the hurdle were half a metre farther away?")]


def sha(file):
    h=sha256()
    with file.open("rb") as fp:
        for chunk in iter(lambda:fp.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def stats(folder,n):
    def get(name):
        with (folder/(name+".csv")).open() as f:
            return list(csv.DictReader(f))
    events=get("events")
    def row(t,label,ev,lev=""):
        r,=[v for v in events if (v["task"],v["label"],v["event"],v["level"])==(t,label,ev,lev)]
        assert int(r["n"])==n
        return r
    race={body:[float(row(body,l,body,"high")["jumps"]) for l in ("raceFixed","raceTall","race")]
          for body in ("cat","walk")}
    def result(ev,label):
        r=row("physics",label,ev)
        return [float(r["finish"]),float(r["metres"])]
    runs={k:[result(k,l) for l in ("Walker","common","special")] for k in ("moon","ice","leg","mix")}
    s,=[v for v in get("seed_means") if v["task"]=="pool" and v["treatment"]=="velocity"
        and v["control"]=="root" and v["metric"]=="metres"]
    assert int(s["n_seeds"])==5
    return dict(games=GAMES,options=OPTIONS,race=race,run=runs,pool=[float(s["b"]),float(s["a"])],
         samples=n,tables={name:sha(folder/(name+".csv")) for name in ("seed_means","events")})


def hook(source):
    # The route changes in the copied controller have a limited, checked surface.
    edits=[
        ("route=which==='cup'?cup:order","route=which==='cup'?cup:which==='field'?window.RACE.field:order"),
        ("cup:()=>start('cup'),menu,notes,help","cup:()=>start('cup'),field:()=>start('field'),menu,notes,help"),
        ('<button data-action="cup">Run the Cup</button>',
         '<button data-action="cup">Cup</button><button data-action="field">Specialists</button>'),
        ("      if(order.includes(id) && !route.includes(id)){",
         "      if(window.RACE.field.includes(id) && route!==window.RACE.field){\n"
         "        history.push([current,route,mode]);route=window.RACE.field;mode='field';go(id,false);return\n"
         "      }\n      if(order.includes(id) && !route.includes(id)){")]
    for a,b in edits:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    return source


def transfer(src,folder,smoke):
    assert sha(src)==EXPECTED,"Classroom archive does not match the reviewed public release"
    home=folder/"classroom"
    home.mkdir(parents=True)
    (folder/"stadium/video").mkdir(parents=True)
    original=["CREDITS.md","classroom/index.html","classroom/facts.js","classroom/notes.js",
        "classroom/events.js","classroom/booth.js","classroom/fonts.css","classroom/stadium.css"]
    original+=["classroom/artwork/"+f for f in ART]
    if not smoke:
        original.extend(["report/Impossible_Olympics.pdf"]+
                        ["stadium/video/"+name+".mp4" for name in OLD])
    with ZipFile(src) as z:
        for entry in original:
            target=folder/entry
            target.parent.mkdir(exist_ok=True,parents=True)
            with z.open("Olympics/"+entry) as fp,target.open("xb") as output:
                shutil.copyfileobj(fp,output,length=1<<20)
    html=home/"index.html"
    s=html.read_text()
    assert '<script defer src="booth.js">' in s
    s=s.replace('<script defer src="booth.js">','<script defer src="scores.js"></script>\n'
                '<script defer src="lineup.js"></script>\n<script defer src="booth.js">')
    s=s.replace('play either full competition in the video folder','open the individual MP4s in stadium/video')
    s=s.replace("</head>",'<link rel="stylesheet" href="tour.css">\n</head>')
    html.write_text(s)
    (home/"booth.js").write_text(hook((home/"booth.js").read_text()))
    for file in ("lineup.js","tour.css"):
        shutil.copyfile(ROOT/"tools"/file,home/file)
    scorecard=stats(ROOT/"results/checks/rehearsal3/stats",2) if smoke else stats(ROOT/"results/analysis",100)
    (home/"scores.js").write_text("window.SPECIAL="+json.dumps(scorecard,ensure_ascii=False)+";\n")
    if not smoke:
        for name,clip in [("jump","Classroom_90")]+[("race-"+k,"race-"+k) for k,_,_ in GAMES]+[(k,k) for k,_,_ in OPTIONS]:
            record=json.loads((FILMS/(clip+".json")).read_text())
            source=FILMS/(clip+".mp4")
            assert sha(source)==record["sha256"]
            target=folder/"stadium/video"/(name+".mp4")
            shutil.copyfile(source,target)
            assert sha(target)==record["sha256"]
        shutil.copyfile(ROOT/"output/pdf/Specialist_Events.pdf",folder/"Specialist_Events.pdf")
        shutil.copyfile(ROOT/"CREDITS.md",folder/"SPECIALIST_CREDITS.md")
        (folder/"START_HERE.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0;url=classroom/index.html"><title>The Impossible Olympics</title>'
            '<a href="classroom/index.html">Open the complete show</a></html>\n')
    check_routes(home,smoke)


def check_routes(home,smoke=False):
    """Check every route against the actual files with the same clock as the player."""
    cmd=["node",str(ROOT/"tools/tour_check.js"),str(home)]
    durations={}
    if smoke:
        cmd.append("--smoke")
    else:
        for path in sorted((home.parent/"stadium/video").glob("*.mp4")):
            raw=subprocess.check_output(["ffprobe","-v","error","-of","csv=p=0",
                                         "-show_entries","format=duration",str(path)])
            durations[path.stem]=float(raw)
        assert len(durations)==len(OLD)+1+len(OPTIONS)+len(GAMES)
    subprocess.run(cmd,input=json.dumps(durations),text=True,check=True)


def pack(folder,target):
    notes=folder/"SHOW.md"
    assert notes.is_file()
    payload=sorted(p for p in folder.rglob("*") if p.is_file())
    manifest={p.relative_to(folder).as_posix():sha(p) for p in payload}
    verify=folder/"CONTENTS.sha256"
    verify.write_text("".join(f"{d}  {n}\n" for n,d in manifest.items()))
    with ZipFile(target,"x",allowZip64=True) as z:
        for p in [*payload,verify]:
            info=ZipInfo((Path("Olympics")/p.relative_to(folder)).as_posix(),date_time=(2000,1,1,0,0,0))
            if p.suffix in {".js",".md",".css",".html"}:
                info.compress_type=ZIP_DEFLATED
            else:
                info.compress_type=ZIP_STORED
            info.external_attr=0o100644<<16
            with z.open(info,"w") as output,p.open("rb") as data:
                shutil.copyfileobj(data,output,length=1<<20)
    with ZipFile(target) as z:
        assert len(z.namelist())==len(payload)+1
        assert z.read("Olympics/CONTENTS.sha256")==verify.read_bytes()
        for file,digest in manifest.items():
            assert sha256(z.read("Olympics/"+file)).hexdigest()==digest
    (target.parent/"SHA256SUMS").write_text(sha(target)+"  "+target.name+"\n")
    print(len(payload),"files verified",target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-zip",type=Path,default=ORIGINAL)
    p.add_argument("--out",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    path=a.out or ROOT/("tmp/combined-test" if a.smoke else "release/show")
    path.mkdir(parents=True,exist_ok=False)
    folder=path/"Olympics"
    transfer(a.from_zip,folder,a.smoke)
    if not a.smoke:
        pack(folder,path/"Combined_Classroom.zip")

