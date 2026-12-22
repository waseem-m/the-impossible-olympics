"""Measure the live CPU path under a caller-selected SDL backend, without writing a race."""
import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from arena_runtime.player import warm
from arena_runtime.registry import Registry
from arena_runtime.desk import Desk, SUGGESTED
from arena_runtime.settings import Ticket
from arena_runtime.broadcast import Stadium
from arena_runtime.projection import Screen

clock = time.perf_counter_ns


def profile(event, ui, screen, folder, frames, key):
    ticket = Ticket(event=event,names=SUGGESTED[event],key=key)
    d = Desk(ui.registry,ticket,folder)
    d.start()
    d.screen = "live"
    screen.show(ui.draw(d))
    timings = []
    start = clock()
    for _ in range(frames):
        if any(row[0]=="quit" for row in screen.events()):
            raise KeyboardInterrupt
        t0 = clock()
        d.tick(.020)
        t1 = clock()
        im = ui.draw(d)
        t2 = clock()
        screen.show(im)
        t3 = clock()
        timings.append((t1-t0,t2-t1,t3-t2,t3-t0))
        if d.race.done:
            break
    elapsed = (clock()-start)*1e-9
    samples = np.array(timings)/1.e6
    return dict(event=event,key=key,frames=len(samples),seconds=round(elapsed,4),
                hz=round(len(samples)/elapsed,2),under_20ms=int(np.sum(samples[:,-1]<=20.)),
                columns=["decisions_and_integration","draw","display","total"],
                mean_ms=samples.mean(0).round(4).tolist(),
                median_ms=np.median(samples,0).round(4).tolist(),
                p95_ms=np.percentile(samples,95,0).round(4).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--frames",type=int,default=300)
    ap.add_argument("--events",nargs="+",default=["earth","mix","hurdles","pool"])
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(1)
    ui = Stadium(Registry())
    screen = Screen()
    result = dict(driver=screen.driver,renderer=os.environ.get("SDL_RENDER_DRIVER","system"),
                  logical_pixels=[1920,1080],cpu_threads=1,rows=[])
    try:
        if not warm(screen):
            return
        with TemporaryDirectory() as folder:
            for event in a.events:
                row = profile(event,ui,screen,folder,a.frames,45017600)
                result["rows"].append(row)
                print(event,row["hz"], row["mean_ms"],flush=True)
    finally:
        screen.close()
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
