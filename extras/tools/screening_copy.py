"""Make and verify lightweight playback copies of the 14 original chapters.

Only a hash-verified classroom release supplies the inputs. Keep the original
50 fps clock and AAC track. Use the large Classroom release for projection.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from double_bill import ORIGINAL, EXPECTED, sha, OLD
from edition.gallery import gallery


def media(path):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,duration,nb_frames",
        "-of", "json", path])
    video, music = json.loads(info)["streams"]
    assert video["codec_name"] == "h264" and music["codec_name"] == "aac"
    assert Fraction(video["r_frame_rate"]) == 50, path
    return video, music


def radio(path):
    row = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", path,
            "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-"])
    return row.decode().strip().split("=")[1]


def transcode(original, dest):
    orig, audio = media(original)
    assert (orig["width"], orig["height"]) == (1920, 1080)
    if not dest.exists():
        temp = dest.with_suffix(".tmp.mp4")
        for crf in (24, 26, 28):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-threads", "2",
                "-i", original, "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1",
                "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-preset", "fast", "-threads", "3",
                "-crf", str(crf), "-maxrate", "1500k", "-bufsize", "2400k",
                "-c:a", "copy", "-movflags", "+faststart", temp], check=True)
            if temp.stat().st_size < 7_600_000:
                break
        assert 0 < temp.stat().st_size < 7_600_000
        temp.replace(dest)
    v, a = media(dest)
    assert (v["width"], v["height"]) == (1280, 720)
    assert v["nb_frames"] == orig["nb_frames"] and v["duration"] == orig["duration"]
    assert a == audio and radio(original) == radio(dest)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "2",
                    "-i", dest, "-f", "null", "-"], check=True)
    return dict(master_sha256=sha(original), copy_sha256=sha(dest), audio_sha256=radio(dest),
                frames=int(v["nb_frames"]), seconds=float(v["duration"]), bytes=dest.stat().st_size)


def build(archive, out):
    assert sha(archive) == EXPECTED, "Classroom source mismatch"
    out.mkdir(parents=True,exist_ok=True)
    book = {}
    gallery(archive, out)
    with ZipFile(archive) as z, TemporaryDirectory(dir=out) as tmp:
        (out/"Presenter.pdf").write_bytes(z.read("Olympics/classroom/Presenter.pdf"))
        for key in OLD:
            name = key+".mp4"
            path = Path(tmp)/name
            with z.open("Olympics/stadium/video/"+name) as fp, path.open("xb") as f:
                shutil.copyfileobj(fp, f, length=1<<20)
            book[key] = transcode(path, out/name)
            print(key, book[key]["frames"], "frames", book[key]["bytes"], "bytes", flush=True)
            path.unlink()
    metadata = dict(original=EXPECTED, width=1280, height=720, fps=50, films=book)
    (out/"screening.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--from-zip", default=ORIGINAL, type=Path)
    args.add_argument("--out", default=Path("tmp/screening"), type=Path)
    op=args.parse_args()
    build(op.from_zip, op.out)
