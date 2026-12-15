"""Render single-seed exhibition footage at real speed with the live HUD."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2 as cv
from show import Show
from hud import draw
from meet import CUP, LIVE_LENGTHS, MODES
from track import preload


def render(mode, seconds, key, path, offset, fps):
    preload()
    show = Show(mode, key, logs=None, seconds=seconds)
    if mode in CUP:
        for previous in CUP[:CUP.index(mode)]:
            show.load(previous)
            show.start()
            show.advance(3 + seconds)
        show.load(mode)

    args = ["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pixel_format","bgr24",
            "-video_size","1920x1080","-framerate",str(fps),"-i","-","-an","-c:v","libx264",
            "-preset","veryfast","-threads","4","-crf","18","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        def frame(n=1):
            im = draw(show)
            for _ in range(n):
                enc.stdin.write(im.data)
        frame(2*fps)
        show.start()
        if offset:
            show.advance(3)
            for _ in range(offset*10):
                show.advance(.1)
                draw(show)
        length = seconds - offset if offset else seconds + 3
        for t in range(length*fps):
            frame()
            show.advance(1/fps)
        assert show.phase == "end" and show.heat.seconds == seconds
        frame(3*fps)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    result = show.latest
    with path.with_suffix(".json").open("x") as f:
        json.dump(result,f,allow_nan=False)
    show.keypress("r")
    show.advance(3+seconds)
    assert not show.warning and show.heat.result()==result
    show.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seconds", type=int, choices=LIVE_LENGTHS, default=20)
    parser.add_argument("--key", type=int, default=81001)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()
    if not 0<=args.offset<args.seconds or args.path.exists() or args.path.with_suffix(".json").exists():
        parser.error("Choose a new MP4 file and a start within the race.")
    render(args.mode,args.seconds,args.key,args.path,args.offset,args.fps)
