"""Test real Studio interactions and save display samples for inspection."""
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
import argparse
import cv2 as cv
import numpy as np

from extra_meet import Ticket,entrant,CLASSROOM
from extra_play import Studio
from practice import ROOT


def test(preview=False):
    cv.setNumThreads(1)
    refs={}
    if preview:
        runners={"cat":entrant("Gauge","Bar sensor","cat","adaptive1/jump/1280"),
                 "leg":entrant("Switch","Announcement","physics","physics4/leg/384"),
                 "flat":entrant("Stride","Earth","physics","Walker")}
        refs={"events":{"cat":["cat"]*3,"leg":["flat","flat","leg"]},"runners":runners}
    env=patch("extra_meet.manifest",return_value=refs) if preview else nullcontext()
    grid=[]
    def still():
        im=st.frame()
        assert im.shape==(1080,1920,3) and 20.<im.mean()<230
        grid.append(cv.resize(im,(800,450),interpolation=cv.INTER_AREA))
    with env:
        st=Studio(Ticket("cat"),logdir=None)
        st.key("c")
        st.key("r")
        st.key("3")
        still()
        assert st.editor.h==[12,26,40,12,40,26,40]
        if not preview:
            (ROOT/"figures").mkdir(exist_ok=True)
            assert cv.imwrite(str(ROOT/"figures"/"course.png"),st.frame())
        st.key("down")
        st.key("left")
        st.click(578,678-5*21)
        st.key("space")
        assert st.ticket.layout==(12,21,39,12,40,26,40)
        assert all(round(l.mask[1][1]*100)==21 for l in st.match.lanes)
        st.key("x")
        st.key("x")
        assert st.ticket.first_x==8.5
        assert all(l.mask[0]==(8.5,.12) and round(l.mask[1][1]*100)==21 for l in st.match.lanes)
        still()
        st.key("backspace")
        assert st.ticket.first_x is None
        st.key("c")
        st.key("r")
        st.key("escape")
        assert st.ticket.layout[1]==21
        st.key("h")
        assert st.ticket.height=="high" and not st.ticket.layout
        st.close()
        st=Studio(Ticket("cat",lab=3),logdir=None)
        still()
        st.key("b")
        assert st.ticket.bar==2
        for _ in range(6):
            st.key("b")
        assert st.ticket.bar==1
        st.key("up")
        assert st.ticket.middle_cm==27
        st.key("down")
        st.key("space")
        st.key("space")
        st.advance(20)
        assert st.phase=="results"
        d=st.match.record()
        st.key("j")
        assert st.verified and st.replaying and st.rate==.25 and st.review==(0,1)
        at=st.clock
        st.advance(.7/.25)
        st.key("space")
        assert st.phase=="paused"
        st.key(".")
        assert abs(st.clock-at-.72)<1.e-7
        still()
        st.key("j")
        assert st.review[0]==1%len(st.match.attempts(st.focus))
        st.key("k")
        assert st.review==(0,1) and st.clock==at
        st.advance(.4/.25)
        still()
        assert st.match.record()==d
        st.key("?")
        still()
        st.key("/")
        st.close()
        st=Studio(Ticket("leg"),logdir=None)
        st.key("space")
        st.key("space")
        st.advance(4.6)
        still()
        st.key("1")
        st.advance(.16)
        assert st.match.manual_at(st.clock) and st.match.world_at(st.clock)==1
        st.key("a")
        st.advance(.4)
        assert not st.match.manual_at(st.clock) and st.match.world_at(st.clock)==3
        still()
        st.advance(20.)
        st.key("r")
        st.advance(4.72)
        assert st.match.world_at(st.clock)==1 and st.match.manual_at(st.clock)
        st.close()
    dest=ROOT/"logs"/("controls-preview.jpg" if preview else "controls-final.jpg")
    assert cv.imwrite(str(dest),np.vstack([np.hstack(grid[i:i+2]) for i in range(0,len(grid),2)]))
    print("Verified review, controls, step, warnings, manual change, playback",dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    test(args.preview)
