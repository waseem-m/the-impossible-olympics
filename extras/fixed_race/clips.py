"""Replay a predeclared development athlete using genuine solver poses."""
import argparse
from contextlib import chdir
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from arena_runtime.graphics import draw_body
from arena_runtime.surface import scene
from geometry import axes
from tier1.common import read, save, sha
from . import courses, sim
from .study import GROUPS, group_name


def render(record,row,path):
    fps=25
    q=np.asarray(row["qpos"])
    scaled = np.arange(round(row["elapsed"]*fps)+1)*(.04/row["dt"])
    sampled=np.minimum(len(q)-1,np.round(scaled).astype(int))
    body="cat" if record["body"]=="cat" else "walk"
    shape,*_=axes(body,q[sampled])
    x=q[sampled,0]-q[0,0]
    colours=((0,0,0),(180,132,54),(221,169,61),(65,132,246))
    scale=48.
    partial=path.with_suffix(".part.mp4")
    encoder=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo",
        "-pixel_format","bgr24","-video_size","1920x1080","-framerate",str(fps),"-i","-",
        "-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",str(partial)],stdin=subprocess.PIPE)
    previous=-7.
    try:
        for i,pos in enumerate(x):
            active=next((s for s in row.get("sections",[]) if s["start"]<=pos<s["end"]),None)
            world=active["law"] if active else 0
            desired=max(-7.,float(pos)-24.)
            previous+=.09*(desired-previous)
            im=np.full((1080,1920,3),(39,24,16),dtype=np.uint8)
            scene(im,world,previous,scale,i/fps,False)
            def px(metres):
                return round((metres-previous)*scale)
            base=774
            for zone in row.get("sections",[]):
                cv.rectangle(im,(px(zone["start"]),base+30),(px(zone["end"]),base+40),colours[zone["law"]],-1)
            for loc,height in row.get("layout",[]):
                cv.line(im,(px(loc),base),(px(loc),base-round(height*scale/100)),(245,245,245),5,cv.LINE_AA)
            cv.line(im,(px(row["distance"]),base-160),(px(row["distance"]),base+55),(240,240,240),3,cv.LINE_AA)
            draw_body(im,body,shape[i],float(pos),0.,px(pos),base,scale,(111,211,255),i/fps,world==3)
            label=f"{record['name']}   /   {row['distance']} m fixed-distance race"
            cv.putText(im,label,(60,70),cv.FONT_HERSHEY_SIMPLEX,1.4,(235,235,235),2,cv.LINE_AA)
            message=f"{i/fps:05.2f} s   |   {pos:.1f} m"
            if active:
                message+=f"   |   {('','gravity','friction','drive')[world]} {active['strength']:.2f}x"
            if i==len(x)-1:
                message+= "   |   LEGAL FINISH" if row["finish"] else f"   |   {row['failure'].replace('_',' ').upper()}"
            cv.putText(im,message,(60,1010),cv.FONT_HERSHEY_SIMPLEX,1.0,(232,232,232),2,cv.LINE_AA)
            repeat=fps if i==len(x)-1 else 1
            for _ in range(repeat):
                encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError("FFmpeg failed")
        partial.replace(path)
    except BaseException:
        encoder.kill()
        encoder.wait()
        raise


def make(archive):
    registration=read(archive/"registration.json")
    roster=registration["historical"]
    calibration=read(archive/"calibration.json")
    early=read(archive/"early-validation.json")
    for group in GROUPS:
        name=group_name(group)
        card=calibration[name]
        if not card["qualified"]:
            continue
        chosen=early["results"][name]["reference"]
        record=next(r for r in roster.values() if r["name"]==chosen)
        out=archive/"presentation"/name
        out.mkdir(parents=True,exist_ok=True)
        if (out/"race.mp4").exists():
            continue
        if (out/"trajectory.json").exists():
            row=read(out/"trajectory.json")
        else:
            key=courses.SEEDS["demo"]+19
            act=sim.load(record)
            if group[1]=="running":
                row=sim.run(record,act,key,courses.template(key,"ordinary",card["easy"]),
                            card["line"],card["cap"],True)
            else:
                row=sim.jump(record,act,key,courses.hurdles(key,group[0],"ordinary",card["easy"]),card["cap"],True)
            save(out/"trajectory.json",dict(row,checkpoint=record["checksum"]))
        with chdir(Path(__file__).resolve().parents[2]/"finals"/"stadium"):
            render(record,row,out/"race.mp4")
        save(out/"manifest.json",dict(sha256=sha(out/"race.mp4"),trajectory=sha(out/"trajectory.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    make(p.parse_args().archive)
