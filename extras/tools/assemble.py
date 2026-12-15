"""Build complete classroom reels with independently addressable chapters.

Keep every input H264 frame. Recreate PCM from the saved cue lists and
encode it once for the whole reel to avoid cumulative AAC priming gaps.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory
import wave
from practice import ROOT,sha,save
from recording import sound

BASE=ROOT/"films"
SEQUENCES={
    "Classroom_90":[
        ("overture","How high is high enough?"),
        ("height-gauge-81001","Cat | Different bars, then just different readings"),
        ("marker-cat","Cat | Take the bar away"),
        ("verdict-cat","Cat | 100 paired starts"),
        ("height-learning-81001","Biped | Do the same with two feet"),
        ("verdict-walk","Biped | 100 paired starts")
    ],
    "Height_Test":[
        ("height-gauge-81001","Cat | Three heights and one tall bar"),
        ("training-room","Practice | The response takes shape"),
        ("marker-cat","Cat | A jump with nothing in the way"),
        ("verdict-cat","Cat | 100 paired approaches"),
        ("height-learning-81001","Biped | Three heights and one tall bar"),
        ("marker-walk","Biped | A jump with nothing in the way"),
        ("verdict-walk","Biped | 100 paired approaches"),
        ("height-shuffled-81001","Biped | The same score with twice the lift"),
        ("photo-review","Biped | Judge the collision at full resolution"),
        ("one-centimetre","Biped | One more centimetre"),
        ("timing","Biped | When to lift the foot"),
        ("half-metre","Biped | A different stride"),
        ("seven","Biped | What one highlight hides"),
        ("reversal","Biped | Truth or twelve?")
    ],
    "Extra_Events":[("race-"+k,t) for k,t in (
        ("cat","Cat hurdles"),("walk","Biped hurdles"),("pool","Swimming"),
        ("earth","Biped | Earth"),("moon","Biped | Moon Bounce"),
        ("ice","Biped | Butter Track"),("leg","Biped | Sleepy Leg"),("mix","Biped | The Medley"))],
}


def call(items):
    return sp.check_output(list(map(str,items)),stderr=None)


def fingerprints(path):
    raw=call(["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-i",path,
              "-an","-map","0:v:0","-fps_mode","passthrough","-pix_fmt","yuv420p","-threads","1",
              "-f","framemd5","-"]).decode().splitlines()
    assert "#tb 0: 1/50" in raw,path
    out=[]
    for row in raw:
        if row.startswith("#"):
            continue
        stream,dts,pts,dur,size,h=[k.strip() for k in row.split(",")]
        assert stream=="0" and int(pts)==int(dts)==len(out) and int(dur)==1
        assert int(size)==1920*1080*3//2
        out.append(h)
    return out


def chapters(seq):
    plan=[]
    offset=0
    for source,title in seq:
        mp4=BASE/(source+".mp4")
        meta=mp4.with_suffix(".json")
        d=json.loads(meta.read_text())
        assert d["name"]==source and sha(mp4)==d["sha256"] and d["fps"]==50
        plan.append(dict(clip=source,title=title,first=offset,start_s=offset/50,frames=d["frames"],
                         sha256=d["sha256"],record=sha(meta)))
        offset+=d["frames"]
    return plan


def verify(path,plan):
    info=json.loads(call(["ffprobe","-v","error","-show_streams","-show_chapters","-of","json",path]))
    video=next(v for v in info["streams"] if v["codec_type"]=="video")
    audio=next(v for v in info["streams"] if v["codec_type"]=="audio")
    count=sum(r["frames"] for r in plan)
    assert int(video["nb_frames"])==count
    assert Fraction(video["r_frame_rate"])==Fraction(video["avg_frame_rate"])==50
    assert video["width"]==1920 and video["height"]==1080 and video["codec_name"]=="h264"
    assert float(video["start_time"])==float(audio["start_time"])==0.,(video["start_time"],audio["start_time"])
    assert audio["codec_name"]=="aac" and audio["sample_rate"]=="48000" and audio["channels"]==2
    assert abs(float(video["duration"])-count/50)<.0001 and abs(float(audio["duration"])-count/50)<.021
    assert len(info["chapters"])==len(plan)
    hashes=fingerprints(path)
    assert len(hashes)==count
    for row,chapter in zip(plan,info["chapters"]):
        assert chapter["tags"]["title"]==row["title"]
        a,b=row["first"],row["first"]+row["frames"]
        assert abs(float(chapter["start_time"])-a/50)<.001 and abs(float(chapter["end_time"])-b/50)<.001
        assert hashes[a:b]==fingerprints(BASE/(row["clip"]+".mp4")),row["clip"]
        print(row["clip"],b-a,"decoded frames identical",flush=True)
    pcm=call(["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-i",path,
              "-map","0:a:0","-vn","-f","s16le","-"])
    assert 0<=len(pcm)//4-count*960<1024
    return dict(name=path.stem,frames=count,seconds=count/50,fps=50,sha256=sha(path),chapters=plan,
                decoded_md5_list_sha256=hashlib.sha256("".join(hashes).encode()).hexdigest(),
                pcm_sha256=hashlib.sha256(pcm).hexdigest())


def build(name,seq,dest,check=False):
    plan=chapters(seq)
    if name=="Classroom_90":
        assert sum(t["frames"] for t in plan)==90*50
        for task,role in (("cat","height-gauge-81001"),("walk","height-learning-81001")):
            role_data=json.loads((BASE/(role+".json")).read_text())["data"]
            result=json.loads((BASE/("verdict-"+task+".json")).read_text())["data"]
            assert result["total"]==100 and not result["preview"] and result["source"]==role_data["source"]
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/(name+".mp4")
    log=out.with_suffix(".json")
    if check:
        assert verify(out,plan)==json.loads(log.read_text())
        return
    if out.exists() or log.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=dest) as td:
        tmp=Path(td)
        chapters_file=tmp/"chapters.txt"
        ff=tmp/"list.ffconcat"
        # Escape apostrophes in the local folder name.
        files=["ffconcat version 1.0"]
        md=[";FFMETADATA1","title=The Impossible Olympics  /  "+name.replace("_"," ")]
        audio=tmp/"mix.wav"
        with wave.open(str(audio),"wb") as music:
            music.setparams((2,2,48000,0,"NONE","not compressed"))
            for item in plan:
                f=BASE/(item["clip"]+".mp4")
                d=json.loads(f.with_suffix(".json").read_text())
                path=str(f).replace("'","'\\''")
                files+=["file '"+path+"'",f"duration {item['frames']/50:.6f}"]
                a=item["first"]
                md+=["[CHAPTER]","TIMEBASE=1/50",f"START={a}",f"END={a+item['frames']}","title="+item["title"]]
                music.writeframes(sound(d["beats"],d["frames"]).astype("<i2").tobytes())
        ff.write_text("\n".join(files)+"\n")
        chapters_file.write_text("\n".join(md)+"\n")
        video=tmp/out.name
        call(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-xerror","-n","-copyts","-threads","1",
              "-f","concat","-safe","0","-i",ff,"-i",audio,"-f","ffmetadata","-i",chapters_file,
              "-map","0:v:0","-map","1:a:0","-map_metadata","2","-map_chapters","2",
              "-c:v","copy","-c:a","aac","-threads:a","1","-b:a","192k","-movflags","+faststart",video])
        report=verify(video,plan)
        video.replace(out)
    save(log,report)
    print(name,report["seconds"],"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path,default=BASE,help="Fresh destination for reassembly. Sources stay in films.")
    p.add_argument("names",nargs="*")
    a=p.parse_args()
    if a.smoke:
        with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
            for verify_only in (False,True):
                build("Practice",SEQUENCES["Height_Test"][:2],Path(tmp),verify_only)
    else:
        for name in (a.names or SEQUENCES):
            build(name,SEQUENCES[name],a.out.resolve(),a.check)
