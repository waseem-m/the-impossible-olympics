"""Assemble a local classroom page. No server or browser extension is required."""
from argparse import ArgumentParser
from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

from theatre.catalogue import PROGRAM, TALK

HERE = Path(__file__).parent
EXTRAS = HERE.parent


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for buf in iter(lambda:f.read(2**20),b""):
            h.update(buf)
    return h.hexdigest()


def relative(home,file):
    return quote(Path(os.path.relpath(file.resolve(),home.resolve())).as_posix(),safe="/-._~")


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("<","\\u003C")


def check(path):
    """Confirm the exact image sequence length, sound, file digest and master ancestry."""
    proof = json.loads(path.with_suffix(".json").read_text())
    if proof["name"]!=path.stem or proof["fps"]!=50:
        raise ValueError("Bad film identity "+str(path))
    n = proof["frames"]
    key = proof["sha256"]
    size = 1080
    proxy = path.with_name(path.stem+"-copy.json")
    if proxy.exists():
        meta = json.loads(proxy.read_text())
        if meta["master_sha256"]!=key or meta["frames"]!=n:
            raise ValueError("Bad master link "+str(path))
        key = meta["copy_sha256"]
        size = 720
    if digest(path)!=key:
        raise ValueError("Altered movie "+str(path))
    streams = json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json",
        "-show_entries","stream=codec_name,width,height,nb_frames,r_frame_rate,duration",path]))["streams"]
    if len(streams)!=2:
        raise ValueError("Expected video and audio")
    v,s = streams
    if (v["codec_name"],v["r_frame_rate"],int(v["nb_frames"]),v["width"],v["height"])!=(
            "h264","50/1",n,size*16//9,size):
        raise ValueError("Unexpected video "+str(path))
    if s["codec_name"]!="aac" or abs(float(s["duration"])-n/50.)>=.04:
        raise ValueError("Unexpected soundtrack "+str(path))
    return dict(frames=n,seconds=n/50,height=size,sha=key,master=proof["sha256"])


def picture(path,tick):
    data = subprocess.check_output(["ffmpeg","-hide_banner","-v","error","-nostdin",
        "-threads","1","-ss",f"{tick/50.:.3f}","-i",path,"-frames:v","1","-an",
        "-filter_threads","1","-vf","scale=960:-2","-c:v","mjpeg","-q:v","3","-f","image2pipe","-"])
    if not data.startswith(b"\xff\xd8") or len(data)<1000:
        raise ValueError("No poster frame "+str(path))
    return "data:image/jpeg;base64,"+b64encode(data).decode()


def mapping(pairs,legal):
    out = {}
    for arg in pairs:
        key,value = arg.split("=",1)
        if key in out or key not in legal or not value:
            raise ValueError("Unknown or duplicated key "+key)
        out[key] = Path(value).resolve(strict=True)
    return out


def page(home,sources,overrides,talk=False):
    films = []
    selected = {s.film:s for s in PROGRAM}
    for story in ([selected[k] for k in TALK] if talk else PROGRAM):
        source = sources.get(story.folder,EXTRAS/story.folder)
        movie = overrides.get(story.film,source/"films"/(story.film+".mp4"))
        if not talk and not movie.exists() and story.folder not in sources:
            continue
        if movie.stem!=story.film or movie.suffix!=".mp4" or not movie.is_file():
            raise ValueError("Wrong clip "+str(movie))
        if not 0<=story.correct<len(story.options)<=4:
            raise ValueError(story.film)
        result = check(movie)
        if not (0<story.poster<result["frames"]):
            raise ValueError("Poster outside "+str(movie))
        evidence = source/story.evidence
        if not evidence.is_file():
            raise FileNotFoundError(evidence)
        film = dict(asdict(story),**result,src=relative(home,movie),proof=relative(home,evidence),
                    image=picture(movie,story.poster))
        films.append(film)
    names = [v["film"] for v in films]
    if not films or len(names)!=len(set(names)) or not overrides.keys()<=set(names):
        raise ValueError("Missing or duplicate movie")
    site = (HERE/"player.html.in").read_text()
    locations = {name:relative(home,EXTRAS/"stadium/fonts"/f"Lato-{name}.ttf")
                 for name in ("Regular","Black","BlackItalic")}
    bonus = {"Final reveal":sources.get("choices",EXTRAS/"choices")/"The_Last_Call.html",
             "Olympic Academy":EXTRAS/"academy/classroom/index.html",
             "Timing challenge":sources.get("rival",EXTRAS/"rival")/"booth/Timing_Challenge.html"}
    extras = {k:relative(home,v) for k,v in bonus.items() if v.is_file()}
    tokens = {**locations,"PROGRAM":encode(films),"MORE":encode(extras)}
    for key,value in tokens.items():
        marker = "@@"+key+"@@"
        if site.count(marker)!=1:
            raise ValueError("Missing template field "+key)
        site = site.replace(marker,value)
    if re.search(r"@@\w+@@",site):
        raise ValueError("Unpopulated template field")
    return site,names


def run(output,places,clips,verify,talk=False):
    roots = mapping(places,{v.folder for v in PROGRAM})
    overrides = mapping(clips,{v.film for v in PROGRAM})
    site,names = page(output.parent,roots,overrides,talk)
    if verify:
        if site!=output.read_text():
            raise ValueError("Generated page differs from the audited local inputs")
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open("x") as f:
            f.write(site)
    print(len(names),"films",", ".join(names),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--source",action="append",default=[],metavar="SECTION=DIR")
    p.add_argument("--film",action="append",default=[],metavar="TITLE=MP4")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--talk",action="store_true",help="Require the three presentation films only")
    z = p.parse_args()
    run(z.dest,z.source,z.film,z.verify,z.talk)
