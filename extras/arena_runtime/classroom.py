"""A scripted walk-through of the actual live controls. No saved animation input."""
from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile

import cv2 as cv
import torch

from arena_runtime.settings import Ticket
from arena_runtime.registry import HERE
from arena_runtime.race import rerun
from arena_runtime.desk import Desk
from arena_runtime.broadcast import Stadium
from arena_runtime.graphics import gold, white, MINT, navy, label, pill, fill
from movies_extra import encode

NAME = "The_Crowd_Experiment"
START, GO = 150, 300
ASK, BACK = GO+247, GO+497
BELL = GO+1000
DECISION = BELL+160
SLOW = DECISION+110  # 6.00 s in the twin review
NORMAL = SLOW+330   # resume 1x from 9.30 s
REVEAL = DECISION+810+165
TOTAL = REVEAL+215
STILLS = (17,133,177,GO+4,GO+160,ASK+8,GO+432,BACK+9,GO+744,BELL+90,
          DECISION+9,SLOW+60,SLOW+196,SLOW+275,NORMAL+150,REVEAL-4,TOTAL-95)


class Walkthrough:
    def __init__(self, folder):
        plan = json.loads((HERE/"examples/photo-lab.json").read_text())
        self.d = Desk(ticket=Ticket(**plan),folder=folder)
        self.ui = Stadium(self.d.registry)
        self.evidence = dict(scope="scripted development exhibition",
            selection="Example photo-lab, usual hurdle trio, audience picks lane two",
            plan="Ask for Moon at 4.94 s and release at 9.94 s. Apply at 5 s and 10 s.")
        self.i = -1

    def advance(self, i):
        if i!=self.i+1:
            raise ValueError("Walkthrough requires ordered frames")
        self.i=i
        d = self.d
        if i==54:
            d.act("vote",1)
        if i==START:
            d.act("start")
        if START<i<=BELL:
            d.tick(.020)
        if i in (ASK,BACK):
            assert d.ms==(i-GO)*20
            d.key("g" if i==ASK else "0")
        if i==BELL:
            assert d.race.done
            d.score()
            assert d.doc["applied"]==2
            assert [r["effective"] for r in d.race.committed]==[5000,10000]
            self.evidence["receipt"] = d.doc
        if i==DECISION:
            d.act("compare")
            self.evidence["comparison"] = d.pair.summary()
            assert d.ms==3800
        if i==SLOW+1:
            assert d.ms==6000
            d.speed=.5
        if i==NORMAL+1:
            assert d.ms==9300
            d.speed=1.
        if DECISION<i<=REVEAL:
            d.tick(.02)
        if i==REVEAL:
            assert d.ms==20000
        if i==TOTAL-1:
            assert rerun(d.doc,d.registry).receipt()==d.doc

    def frame(self, i):
        self.advance(i)
        return self.render()

    def render(self):
        i, d = self.i, self.d
        im = self.ui.draw(d)
        if i<START:
            pill(im,"THE CROWD EXPERIMENT    /    SCRIPTED DEMO",840,32,1036,74,navy,MINT,32)
            fill(im,35,905,1205,131,navy)
            label(im,"Can the crowd change a clean jump?",60,947,43,gold,face="BlackItalic")
            label(im,"One start. Seven solid bars. Watch Gauge in lane two.",60,1005,29,white)
        elif GO<=i<BELL:
            message = ""
            if i<GO+144:
                message = "The same start will run twice. First, the crowd gets a say."
            elif GO+157<=i<ASK:
                message = "Vote for the Moon. What happens to the landing?"
            elif GO+336<=i<BACK:
                message = "Gravity is at 25%. Watch the gap beneath the feet."
            elif GO+621<=i<GO+781:
                message = "Gravity is back to normal. Did the change cost a jump?"
            if message:
                pill(im,message,102,258,1716,68,navy,gold,33)
        elif BELL <= i < DECISION:
            fill(im,0,802,1920,130,navy)
            label(im,"One question left. What if nobody had touched the controls?",
                  960,865,36,gold,.5,"BlackItalic")
        elif SLOW <= i <= NORMAL+30:
            bar = d.doc["lanes"][1]["bars"][2]
            when = bar["hit"] * d.race.lanes[1].dt
            assert when >= 0
            caption = ("Can Gauge keep the lead over the third hurdle?"
                       if d.ms < when else f"Gauge hits bar three at {when/1000:.2f} s. Watch the landing.")
            fill(im,0,897,1920,79,navy)
            label(im,caption,960,936,31,gold,.5,"BlackItalic")
        elif i>=REVEAL:
            left,right = d.pair.crowd.race.lanes[1].result(),d.pair.scheduled.race.lanes[1].result()
            def stat(r):
                jumps = sum(b["jump"] for b in r["bars"])
                return f"{jumps}/7 jumps   •   {r['mm']/1000:.3f} m"
            fill(im,0,118,1920,217,navy)
            label(im,"GAUGE    /    ONE START",54,185,39,white,face="BlackItalic")
            label(im,"Every pose matched through 5.00 s",53,267,27,white)
            label(im,"Crowd race",900,183,28,gold,.5)
            label(im,stat(left),900,263,36,gold,.5)
            label(im,"Schedule alone",1546,183,28,MINT,.5)
            label(im,stat(right),1546,263,36,MINT,.5)
            fill(im,0,959,1920,121,navy)
            label(im,"One controlled demonstration. Try a different start before drawing a conclusion.",
                  960,1027,30,white,.5)
        return im


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    p.add_argument("--preview",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    dst = args.destination
    dst.mkdir(exist_ok=False,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        lab = Walkthrough(Path(tmp))
        if args.preview:
            for i in range(TOTAL):
                lab.advance(i)
                if i in STILLS:
                    im = lab.render()
                    assert cv.imwrite(str(dst/f"frame-{i}.jpg"),cv.resize(im,(960,540),interpolation=cv.INTER_AREA))
            (dst/"outcome.json").write_text(json.dumps(lab.evidence,indent=2))
        else:
            beats = [(0,"intro"), (START,"tick"), (START+50,"tick"), (START+100,"tick"),
                     (GO,"go"), (GO+250,"tick"), (GO+500,"tick"), (BELL,"end"),
                     (DECISION,"intro"), (REVEAL,"end")]
            encode(NAME,TOTAL,lab.frame,beats,destination=dst,stills=STILLS,evidence=lab.evidence)
        for name in ("observed","schedule_only"):
            r=lab.evidence["comparison"][name]
            print(name,[(a["name"],a["mm"],a["legal"]) for a in r["lanes"]])


if __name__=="__main__":
    main()
