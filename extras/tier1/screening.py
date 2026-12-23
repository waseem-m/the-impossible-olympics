"""Make portable copies of the numbered classroom heats. Raw recordings remain untouched."""
import argparse
import json
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory

from tier1.common import HERE, sha, save


def inspect(path, frames):
    meta = json.loads(check_output(["ffprobe", "-v", "error", "-of", "json", "-show_streams", path]))
    video, audio = meta["streams"]
    assert video["avg_frame_rate"] == "50/1" and frames == int(video["nb_frames"])
    assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
    assert (video["width"], video["height"]) == (1280, 720)
    assert abs(float(audio["duration"])-frames/50) < .05
    run(["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-i",path,
         "-map","0","-f","null","-"], check=True)


def prepare(source, target, name):
    assert Path(name).name == name
    f = source/(name+".mp4")
    r = json.loads(f.with_suffix(".json").read_text())
    assert sha(f) == r["sha256"] and r["fps"] == 50
    dst = target / f.name
    receipt = dst.with_suffix(".json")
    target.mkdir(parents=True, exist_ok=True)
    if dst.exists() or receipt.exists():
        b = json.loads(receipt.read_text())
        assert sha(dst) == b["sha256"] and b["master"] == r
        inspect(dst,r["frames"])
        print("Checked",name,flush=True)
        return
    with TemporaryDirectory(dir=target) as tmp:
        tmp = Path(tmp)/f.name
        run(["ffmpeg","-nostdin","-v","error","-xerror","-n","-threads","1","-filter_threads","1",
             "-i",f,"-vf","scale=1280:720:flags=lanczos","-c:v","libx264","-threads","2",
             "-preset","fast","-crf","23","-pix_fmt","yuv420p","-c:a","copy",
             "-movflags","+faststart",tmp],check=True)
        inspect(tmp,r["frames"])
        tmp.replace(dst)
    save(receipt,dict(master=r,sha256=sha(dst),frames=r["frames"],fps=50,dimensions=[1280,720]))
    print(name,sha(dst)[:14],dst.stat().st_size,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("name",nargs="+")
    p.add_argument("--out",type=Path,default=HERE/"films")
    args=p.parse_args()
    for name in args.name:
        prepare(args.source,args.out,name)
