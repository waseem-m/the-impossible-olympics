"""Build the two competition endings from the exact encoded video frames and verify them.

Usage: ./stadium/run finish.py [qualifier ...] [--cups]
"""
import argparse
from pathlib import Path
import csv
import hashlib
import json
import subprocess as sp
import tempfile
import cv2 as cv
import numpy as np
from movie import files, timeline

VID=Path("video")
OUT=Path("../generated/media")
COMMON=files[:4]
ALTERNATIVES={"cup-moon":COMMON+["medley"],"cup-ice":COMMON+["reverse"]}
TITLES={"qualifier":"Qualifier","moon":"Moon Bounce","butter":"Butter Track","sleepy":"Sleepy Leg",
        "medley":"Medley · Moon first","reverse":"Medley · Ice first"}
FF=["ffmpeg","-nostdin","-v","error","-xerror","-threads","2"]
cv.setNumThreads(1)


def probe(f):
    data=sp.check_output(["ffprobe","-v","error","-show_streams","-show_chapters","-of","json",str(f)])
    info=json.loads(data)
    video,audio=[s for s in info["streams"] if s["codec_type"] in ("video","audio")]
    assert (video["width"],video["height"],video["codec_name"],video["avg_frame_rate"])==(1920,1080,"h264","50/1")
    assert video["pix_fmt"]=="yuv420p" and float(video["start_time"])==0.
    n=int(video["nb_frames"])
    assert float(video["duration"])==n/50
    assert (audio["channels"],audio["sample_rate"],audio["codec_name"])==(2,"48000","aac")
    assert abs(float(audio["start_time"]))<.001 and abs(float(audio["duration"])-n/50)<.002
    return n,info


def join(key,parts):
    target=VID/(key+".mp4")
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir="cache") as td:
        temp=Path(td)
        frames=0
        chapters=[";FFMETADATA1"]
        sources=[]
        audio=[]
        for i,tag in enumerate(parts):
            source=VID/(tag+".mp4")
            n,_=probe(source)
            silent=temp/f"{i}.mp4"
            sp.run(FF+["-i",str(source),"-an","-c:v","copy",str(silent)],check=True)
            sources.append(f"file '{i}.mp4'")
            chapters+=["[CHAPTER]","TIMEBASE=1/50","START="+str(frames),"END="+str(frames+n),"title="+TITLES[tag]]
            frames+=n
            audio.append(f"[{i+1}:a]atrim=end_sample={n*960},asetpts=PTS-STARTPTS[s{i}]")
        sound=";".join(audio)+";"+"".join(f"[s{i}]" for i in range(len(parts)))+f"concat=n={len(parts)}:v=0:a=1[out]"
        (temp/"shots").write_text("\n".join(sources)+"\n")
        (temp/"index").write_text("\n".join(chapters)+"\n")
        inputs=["-f","concat","-safe","1","-i",str(temp/"shots")]
        for tag in parts:
            inputs+=["-i",str(VID/(tag+".mp4"))]
        inputs+=["-f","ffmetadata","-i",str(temp/"index")]
        args=FF+inputs+["-filter_complex_threads","1","-filter_complex",sound,"-map","0:v","-map","[out]",
            "-map_chapters",str(1+len(parts)),"-c:v","copy","-c:a","aac","-b:a","192k",
            "-movflags","+faststart",str(temp/"cup.mp4")]
        sp.run(args,check=True)
        count,report=probe(temp/"cup.mp4")
        assert count==frames and [c["tags"]["title"] for c in report["chapters"]]==[TITLES[t] for t in parts]
        (temp/"cup.mp4").rename(target)


def decoded(f,samples):
    """Fingerprint all decoded frames in display order, and check audio for silence or clipping."""
    frames={}
    with tempfile.TemporaryDirectory(dir="cache") as td:
        out=Path(td)/"decoded.md5"
        args=FF+["-filter_threads","1","-i",str(f),"-map","0:v","-threads","1","-f","framemd5",str(out)]
        if samples:
            choose="select="+"+".join(f"eq(n\\,{int(j)})" for j in sorted(samples))
            args+=["-map","0:v","-vf",choose,"-fps_mode","passthrough","-threads","1","-pix_fmt","bgr24","-f","rawvideo","pipe:1"]
            raw=sp.check_output(args)
            frames=dict(zip(sorted(samples),np.frombuffer(raw,np.uint8).reshape(len(samples),1080,1920,3)))
        else:
            sp.run(args,check=True)
        lines=out.read_text().splitlines()
    data=[l.split(",") for l in lines if not l.startswith("#")]
    assert [int(r[2]) for r in data]==list(range(len(data)))
    raw=sp.check_output(FF+["-i",str(f),"-vn","-ac","1","-ar","24000","-f","f32le","-"])
    a=np.frombuffer(raw,"<f")
    rms=float(np.sqrt(np.mean(a*a)))
    peak=float(np.max(np.abs(a)))
    assert .003<rms<.35 and .15<peak<1.025
    return [r[-1].strip() for r in data],rms,peak,frames


def verify(key):
    path=VID/(key+".mp4")
    n,_=probe(path)
    samples=set() if key in ALTERNATIVES else {25,196,225,n-3,*np.linspace(228,n-12,10,dtype=int)}
    hashes,rms,peak,decoded_frames=decoded(path,samples)
    assert len(hashes)==n
    (OUT/(key+".md5")).write_text("\n".join(hashes)+"\n")
    row=dict(clip=key,frames=n,seconds=n/50,rms=rms,peak=peak,unique=len(set(hashes)),
             sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest())
    if key in ALTERNATIVES:
        expected=[]
        for label in ALTERNATIVES[key]:
            expected+=(OUT/(label+".md5")).read_text().splitlines()
        assert hashes==expected, "A decoded cup frame changed"
        row["max_image_error"]=""
    else:
        i=files.index(key)
        frames=list(timeline(str(i) if i<6 else key))
        assert len(frames)==n
        errors=[]
        for index,actual in decoded_frames.items():
            h,t,start,end=frames[index]
            ideal=h.frame(t,start,end)
            errors.append(float(cv.absdiff(ideal,actual).mean()))
            if index in (25,225,n-3) or index==sorted(samples)[7]:
                cv.imwrite(str(OUT/f"{key}-{index}.jpg"),actual,[cv.IMWRITE_JPEG_QUALITY,94])
        row["max_image_error"]=max(errors)
        assert max(errors)<7.,errors
        assert row["unique"]>=.35*n
    (OUT/(key+".json")).write_text(json.dumps(row,indent=2))
    print(row,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="*")
    p.add_argument("--cups",action="store_true")
    a=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    for k in a.names or ([] if a.cups else files):
        assert k in files
        verify(k)
    if a.cups:
        for tag,parts in ALTERNATIVES.items():
            for name in parts:
                if not (OUT/(name+".json")).is_file():
                    verify(name)
            join(tag,parts)
            verify(tag)
    data=[json.loads(file.read_text()) for file in sorted(OUT.glob("*.json"))]
    with (OUT/"movies.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


if __name__=="__main__":
    main()
