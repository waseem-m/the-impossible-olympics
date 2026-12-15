"""Deterministic stadium cuts from physically integrated frames, with generated audio."""
from pathlib import Path
import json
import os
import argparse
import subprocess as sp
import tempfile
import cv2 as cv
import numpy as np
from scipy.io import wavfile
from recording import sound
from practice import ROOT,OUT,environment,save,sha
from measure import spec
from lens_extra import (snapshot,flight_image,colors,navy,white,black,gold,CHARCOAL,
                        typefit as txt,chip,marque,draw_bar,athlete,slash,AA,MINT,RED,point,COLD)
from extra_meet import Race,Ticket,plain,replay
from extra_screen import Field

FPS=50
DEST=ROOT/"films"
cv.setNumThreads(1)


def encode(name,total,make,beats,destination=DEST,stills=(),evidence=None):
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/(name+".mp4")
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        base=Path(tmp)
        audio=base/"sound.wav"
        final=base/"ready.mp4"
        wavfile.write(audio,48000,sound(beats,total))
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-n","-f","rawvideo","-pixel_format","bgr24",
             "-video_size","1920x1080","-framerate","50","-i","-","-i",str(audio),
             "-map","0:v","-map","1:a","-c:v","libx264","-crf","17","-threads","2","-preset","veryfast",
             "-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-movflags","+faststart",
             "-metadata","title=The Impossible Olympics  /  "+name.replace("-"," ").title(),str(final)]
        proc=sp.Popen(cmd,stdin=sp.PIPE)
        try:
            for i in range(total):
                image=make(i)
                if image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
                    raise ValueError("Unexpected output")
                proc.stdin.write(image.tobytes())
                if i in stills:
                    d=destination/"stills"
                    d.mkdir(exist_ok=True)
                    assert cv.imwrite(str(d/f"{name}-{i:04}.jpg"),image,[cv.IMWRITE_JPEG_QUALITY,96])
        finally:
            proc.stdin.close()
            code=proc.wait()
        if code!=0:
            raise RuntimeError("Video encoding failed")
        count=int(sp.check_output(["ffprobe","-v","error","-select_streams","v","-show_entries",
                                   "stream=nb_frames","-of","default=nk=1:nw=1",str(final)]))
        if count!=total:
            raise ValueError("Unexpected encoded frame count")
        final.replace(path)
    save(destination/(name+".json"),plain(dict(name=name,frames=total,fps=FPS,sha256=sha(path),
                                                 beats=beats,data=evidence)))
    print("Encoded",path,flush=True)


def individual(lane,bar_index,frame,source,subtitle=None):
    key=lane.ticket.key
    bar=lane.detail[bar_index]
    i=min(len(lane.q)-1,max(0,int(frame)))
    if not hasattr(lane,"poses"):
        lane.poses=np.array([lane.pose(j) for j in range(len(lane.q))])
        lane.track=np.asarray(lane.q)[:,0]-lane.x0
    anchor=960-(lane.track[i]-bar["x"])*145
    return flight_image(lane.ticket.task,lane.poses,lane.track,lane.dt,bar,i,lane.name,colors[lane.i],
                        subtitle or f"{source}    /    {key}",origin=anchor)


def pilot():
    from extra_meet import Lane,entrant
    t=Ticket(event="cat",key=90104)
    l=Lane(t,entrant("Blitz trained","Mixed heights","cat","high1/spring/448"),0)
    while not l.done:
        l.sample(0)
    ref=json.loads((OUT/"first-flight.json").read_text())
    assert l.info["digest"]==ref["metrics"]["digest"] and l.detail[0]==ref["bar"]
    b=l.detail[0]
    seq=list(range(b["cross"]-78,b["cross"]+65))
    # 100 Hz physics played at 50 Hz, with a labelled hold on the first crossing.
    seq=seq[:78]+[b["cross"]]*64+seq[78:]
    def shot(f):
        subtitle="FREEZE    /    90104" if 78<=f<142 else "½ SPEED    /    90104"
        return individual(l,0,seq[f],"PRACTICE",subtitle)
    encode("pilot-jump",len(seq),shot,[(0,"intro"),(78,1),(160,"end")],
           stills=(19,77,160,200),evidence=dict(ticket=plain(t.__dict__),ticks=seq,
                                                source=ref,selection="Early selected screen"))
    l.close()


if __name__=="__main__":
    pilot()
