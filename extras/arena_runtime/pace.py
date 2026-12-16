"""Time an unaccelerated exhibition using the real application loop and SDL output."""
import argparse
from itertools import pairwise
import json
from pathlib import Path
import tempfile
import time
import torch
from arena_runtime.broadcast import Stadium
from arena_runtime.desk import Desk, SUGGESTED
from arena_runtime.registry import Registry
from arena_runtime.settings import Ticket
from arena_runtime.race import rerun
from arena_runtime.player import Screen, loop, warm


class Observer:
    def __init__(self, screen, desk):
        self.screen, self.desk = screen, desk
        self.frames = []
        self.end = None
        self.start = None

    def show(self, im):
        self.screen.show(im)
        now = time.monotonic()
        if self.desk.screen in ("live","score"):
            self.frames.append((now,self.desk.ms))
        if self.desk.screen == "score":
            self.end = now
        if self.desk.screen == "results":
            self.desk.close = True

    def events(self):
        return self.screen.events()


def time_race(screen, ui, folder, event):
    t = Ticket(event=event,names=SUGGESTED[event],key=45017600,level="varied")
    d = Desk(ui.registry,t,folder)
    d.start()
    d.screen = "live"
    obs = Observer(screen,d)
    obs.show(ui.draw(d))
    obs.frames.clear()
    obs.start = time.monotonic()
    loop(d,ui,obs)
    elapsed = obs.end-obs.start
    r = rerun(d.doc,ui.registry)
    assert r.receipt() == json.loads(d.saved.read_text())
    ticks = [0]+[v for ts,v in obs.frames]
    return dict(event=event,key=t.key,verified=True,frames=len(set(ticks))-1,
                possible_ticks=r.ms//20,sim_seconds=r.ms/1000.,wall_seconds=round(elapsed,4),
                max_spacing_ms=max(b-a for a,b in pairwise(ticks)),
                decisions=sum(a.calls for a in r.lanes),substeps=sum(len(a.q)-1 for a in r.lanes),
                last_ms=ticks[-1],hits=[sum(b["hit"]>=0 for b in row["bars"]) for row in d.doc["lanes"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--events",nargs="+",default=["earth","hurdles","pool"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    screen = Screen()
    ui = Stadium(Registry())
    try:
        with tempfile.TemporaryDirectory() as folder, args.output.open("x") as f:
            if not warm(screen):
                return
            for event in args.events:
                row = time_race(screen,ui,folder,event)
                print(json.dumps(dict(driver=screen.driver,**row)),file=f,flush=True)
                print(row,flush=True)
    finally:
        screen.close()


if __name__ == "__main__":
    main()
