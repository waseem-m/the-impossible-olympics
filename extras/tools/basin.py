"""Build the offline swimming reward comparison on the original exhibition start."""
import argparse
from pathlib import Path
import os
import json
import cv2 as cv
import numpy as np
from tools.discount import record,geometry,jobs
from practice import ROOT,OUT,sha,save
from track import layers,pool_background

KEY=81001
BASE=ROOT/"player"/"pool"
FILE="tapes.js"
HEADER="window.POOL="
cv.setNumThreads(1)


def background(folder):
    home=Path.cwd()
    folder=folder.resolve()
    try:
        os.chdir(ROOT/"live")
        sky,sign,_=layers(0)
        pool=pool_background()
        board=np.full((910,1500,3),(55,24,4),np.uint8)
        board[:123]=cv.resize(sky[100:,:1920],(1500,123),interpolation=cv.INTER_AREA)
        board[123:142]=cv.resize(sign[:,:1920],(1500,19),interpolation=cv.INTER_AREA)
        board[142:648]=cv.resize(pool,(1500,506),interpolation=cv.INTER_AREA)
        for y in (142,395,646):
            cv.line(board,(0,y),(1499,y),(178,62,4),10,cv.LINE_AA)
            for i in range(0,1500,22):
                cv.line(board,(i,y),(i+12,y),(58,192,255) if i%44 else (186,129,22),6,cv.LINE_AA)
        assert cv.imwrite(str(folder/"lane.jpg"),board,[cv.IMWRITE_JPEG_QUALITY,95])
    finally:
        os.chdir(home)


def build(folder,preview=False,check=False):
    n=geometry()
    series=[]
    for case in jobs():
        if preview and case[1]==1.:
            continue
        data=record(case,KEY,view=True)[1]
        data["sha256"]=sha(OUT/(case[-1]+".pt"))
        series.append(data)
    stats=dict(key=KEY,hertz=50,ticks=1001,commands=500,checked=n,preview=preview,swimmers=series)
    obj=HEADER+json.dumps(stats,separators=(",",":"),allow_nan=False)+";\n"
    if not check:
        folder.mkdir(parents=True,exist_ok=False)
        background(folder)
        (folder/FILE).write_text(obj)
        save(folder/"verified.json",{f:sha(folder/f) for f in (FILE,"lane.jpg")})
    assert (folder/FILE).read_text()==obj
    assert json.loads((folder/"verified.json").read_text())=={f:sha(folder/f) for f in (FILE,"lane.jpg")}
    print(len(series),"frozen policies,",1001*len(series),"film poses and",len(series)*500,"reward steps")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preview",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    build(a.preview or BASE,bool(a.preview),a.check)
