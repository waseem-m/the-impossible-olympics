"""A silent demo from the first prespecified Earth start of the finalist panel."""
import argparse
from pathlib import Path
import os
from subprocess import Popen,PIPE,check_output

import cv2
import numpy as np

from actors import actor
from archive_store import artifacts
from arena_runtime.graphics import draw_body, fill, pill
from arena_runtime.surface import scene
from art27 import colors, gold, navy, white
from athlete_audit.benchmark import contestant, reader
from geometry import axes
from lens_extra import typefit
from refinement.residual import CorrectionLane, EARTH_PARENT
from overnight.hybrid import JointLane
from tier1.common import read,save,sha,stamp
from tier1.lane import Lane
from tier1.sprint import heat
from track import BASES,race_camera

STUDIES=("pace","pace-long-v2","joint-target")
REFERENCE=EARTH_PARENT


def capture(group,key):
    item=group["item"]
    rec=item["record"]
    path=Path(item["path"])
    assert sha(path)==item["sha256"]
    method=item["study"]
    if method in STUDIES:
        factory=JointLane if method=="joint-target" else CorrectionLane
        env=factory(rec,EARTH_PARENT,arm=item["name"].split("-",1)[-1])
        command=actor(path)
    else:
        env=Lane("biped")
        act=contestant(rec)
        sense=None

        def command(_):
            nonlocal sense
            if sense is None:
                sense,_=reader(rec,env,20,running=True)
            return act(sense())
    try:
        row,poses,_=heat(env,command,key,"earth",record=True)
        prior=next(r for r in group["rows"] if r["key"]==key)
        assert all(row[k]==prior[k] for k in ("trace","start","commands","metres"))
        limbs,*_=axes("walk",poses)
        return dict(x=poses[:,0]-poses[0,0],height=poses[:,1],limbs=limbs,receipt=row)
    finally:
        env.close()


def main(study):
    os.chdir(Path(__file__).resolve().parents[1]/"live")
    repo=artifacts("overnight-finalists-v2")
    base=artifacts("overnight-replay-v2" if study=="pace" else "overnight-replay-fast",expected=64<<20)
    base.mkdir()
    key=read(repo/"registration.json")["keys"][0]
    earth=[g for g in read(repo/"independent.json") if g["item"]["category"]=="earth"]
    chosen=[g for g in earth if g["item"]["study"]==study]
    assert len(chosen)==1
    chosen+= [next(g for g in earth if g["item"]["name"]==n and g["item"]["study"]=="frozen")
              for n in (REFERENCE,"Leap")]
    captures=[capture(c,key) for c in chosen]
    label = "Pace finalist" if study=="pace" else "Fastest finalist"
    names=(label,"Frozen speed benchmark","Leap • stability benchmark")
    filename=base/"first-earth-start.mp4"
    proc=Popen(["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo","-pix_fmt","bgr24",
                 "-s","1280x720","-r","25","-i","pipe:0","-c:v","libx264","-threads","2",
                 "-crf","21","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",
                 str(filename)],stdin=PIPE)
    camera=(None,None)
    with proc.stdin as stream:
        for i in range(500):
            k=i*5
            im=np.empty((1080,1920,3),np.uint8)
            ticks=[min(k,len(c["x"])-1) for c in captures]
            xs=[float(c["x"][t]) for c,t in zip(captures,ticks)]
            h=max(float(c["height"][t]) for c,t in zip(captures,ticks))
            camera=race_camera(min(xs),max(xs),141/max(h+1.02,1.),.04,*camera)
            cam,s=camera
            left=cam-1100/s
            scene(im,0,left,s,i/25,False)
            fill(im,0,0,1920,119,navy)
            fill(im,0,974,1920,106,navy)
            typefit(im,"THE IMPOSSIBLE OLYMPICS",52,68,48,white,face="BlackItalic",width=1210)
            typefit(im,f"EARTH • {i/25:04.1f} s",1460,68,41,gold,width=395)
            typefit(im,"ONE MATCHED START   |   ALL 96 STARTS ARE INCLUDED IN THE RESULTS TABLE",
                    52,1037,26,white,width=1790)
            for j,(tag,c,t,x) in enumerate(zip(names,captures,ticks,xs)):
                y=BASES[j]
                draw_body(im,"walk",c["limbs"][t],x,0.,(x-left)*s,y,s,colors[j],i/25)
                pill(im,tag,40,y-140,300,38,navy,colors[j],23)
                label=f"{x:05.1f} m" if k<len(c["x"])-1 or c["receipt"]["survive"] else f"{x:05.1f} m • fall"
                pill(im,label,40,y-91,250,38,navy,white,23)
            small=cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA)
            stream.write(memoryview(np.ascontiguousarray(small)))
    assert proc.wait()==0
    probe=check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
           "stream=width,height,nb_frames,avg_frame_rate","-of","csv=p=0",str(filename)],text=True).strip()
    assert probe=="1280,720,25/1,500",probe
    save(base/"receipt.json",dict(key=key,video=sha(filename),panel=sha(repo/"registration.json"),
          played=[dict(label=n,checkpoint=g["item"]["sha256"],trace=c["receipt"]["trace"],
                       finish=c["receipt"]["survive"],distance=c["receipt"]["metres"])
                  for n,g,c in zip(names,chosen,captures)],duration_seconds=20.,fps=25,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--study",choices=("pace","joint-target"),default="pace")
    main(p.parse_args().study)
