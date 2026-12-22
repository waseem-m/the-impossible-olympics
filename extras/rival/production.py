"""Optional NVIDIA video writer. Uses the same CPU-drawn frames and original stadium sound."""
import json
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory
from time import monotonic

import cv2 as cv
import numpy as np
from scipy.io import wavfile
from academy.cinema import output,verify_film
from extra_meet import plain
from practice import sha
from recording import sound


def compressed(film,source,dest,gpu):
    dest.mkdir(parents=True,exist_ok=True)
    base = film.name
    master = source/(base+".mp4")
    ref = source/(base+".json")
    file = dest/master.name
    record = dest/ref.name
    receipt = dest/(base+"-copy.json")
    if any(p.exists() for p in (file,record,receipt)):
        raise FileExistsError(base)
    assert sha(master)==json.loads(ref.read_text())["sha256"]
    cmd = (["h264_nvenc","-preset","p6","-tune","hq","-rc","vbr","-cq","24","-b:v","2400k",
            "-maxrate","3600k","-bufsize","7200k"] if gpu else
           ["libx264","-threads","2","-crf","21","-preset","fast","-maxrate","3600k","-bufsize","7200k"])
    with TemporaryDirectory(dir=dest) as tmp:
        video = Path(tmp)/file.name
        sp.run(["ffmpeg","-nostdin","-v","error","-n","-threads","2","-i",str(master),
                "-vf","scale=1280:720:flags=lanczos","-filter_threads","2","-c:v",*cmd,
                "-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",str(video)],check=True)
        video.replace(file)
    record.write_bytes(ref.read_bytes())
    receipt.write_text(json.dumps(dict(master_sha256=sha(master),frames=film.total,
                                        copy_sha256=sha(file),codec=cmd[0]),indent=2)+"\n")
    verify_film(film,dest)


def make(film,dest,gpu=False,preview=False):
    dest.mkdir(parents=True,exist_ok=True)
    target = dest/(film.name+(".jpg" if preview else ".mp4"))
    if target.exists():
        raise FileExistsError(target)
    if preview or not gpu:
        output(film,dest,preview)
        if not preview:
            verify_film(film,dest)
        return
    if target.with_suffix(".json").exists():
        raise FileExistsError(target.with_suffix(".json"))
    tick = monotonic()
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        audio = path/"stadium.wav"
        movie = path/"master.mp4"
        wavfile.write(audio,48000,sound(film.beats,film.total))
        enc = ["h264_nvenc","-preset","p6","-tune","hq","-rc","vbr","-cq","17",
               "-b:v","0","-pix_fmt","yuv420p"]
        cmd = ["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-f","rawvideo",
               "-pixel_format","bgr24","-video_size","1920x1080","-framerate","50","-i","-",
               "-i",str(audio),"-map","0:v","-map","1:a","-filter_threads","2",
               "-c:v",*enc,"-c:a","aac","-b:a","192k","-movflags","+faststart",
               "-metadata","title=The Impossible Olympics  /  "+film.name.replace("_"," "),str(movie)]
        with sp.Popen(cmd,stdin=sp.PIPE) as encoder:
            for i in range(film.total):
                frame = film.frame(i)
                assert frame.shape==(1080,1920,3) and frame.dtype==np.uint8
                encoder.stdin.write(frame.tobytes())
                if i in film.stills:
                    still = dest/"stills"/f"{film.name}-{i:04d}.jpg"
                    still.parent.mkdir(exist_ok=True)
                    assert cv.imwrite(str(still),frame,[cv.IMWRITE_JPEG_QUALITY,96])
                if i%250==0:
                    print("frames",i,film.total,round(monotonic()-tick,2),flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Hardware encoder failed. Use a fresh destination and the CPU writer.")
        movie.replace(target)
    meta = plain(dict(name=film.name,frames=film.total,fps=50,sha256=sha(target),beats=film.beats,
                      data=film.evidence,video=enc,seconds=round(monotonic()-tick,3)))
    target.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    verify_film(film,dest)
