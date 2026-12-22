"""Optional SDL rehearsal with a specified human press. No display or hardware changes."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic, process_time

import cv2 as cv
import numpy as np
import torch

from arena_runtime import player
from arena_runtime.projection import Screen
from rival import stadium as s, duel as d


def run(folder,card):
    folder.mkdir(parents=True,exist_ok=False)
    desk = d.Desk(card,folder)
    board = s.Booth(None)
    samples,changes = [],[]

    class Stage(Screen):
        def events(self):
            for event in super().events():
                if event[0]=="quit":
                    raise RuntimeError("Window closed during rehearsal")
            if desk.screen=="home" and not changes:
                changes.append("ready")
                return [("key","space")]
            if desk.screen=="live" and desk.ms>=4540 and desk.match.can_act:
                changes.append("press")
                return [("key","space")]
            if desk.screen=="results" and changes[-1]=="results":
                return [("quit",)]
            return []

        def show(self,im):
            super().show(im)
            if desk.screen=="live":
                samples.append((desk.ms,monotonic(),process_time()))
            if desk.screen=="results":
                changes.append("results")

    torch.set_num_threads(1)
    cv.setNumThreads(1)
    win = Stage()
    try:
        player.loading(win,"Checking timing…")
        s.sky(card.runner=="all")
        d.rule(card.seed)
        player.loop(desk,board,win)
    finally:
        win.close()
    assert changes==["ready","press","results"] and desk.saved
    replay = d.repeat(json.loads(desk.saved.read_text()))
    assert replay.record()==desk.result
    ms,elapsed,cpu = np.array(samples).T
    assert np.all(np.diff(ms)>0)
    summary = dict(driver=win.driver,receipt=desk.saved.name,presented=len(ms),seconds=elapsed[-1]-elapsed[0],
                   process=cpu[-1]-cpu[0],simulated=(ms[-1]-ms[0])/1000,
                   median_ms=float(np.median(np.diff(elapsed)))*1000,
                   p95_ms=float(np.quantile(np.diff(elapsed),.95))*1000,
                   gaps_over_40ms=int(np.sum(np.diff(ms)>40)),sent_at=desk.result["pressed"]/500)
    (folder/"rehearsal.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("folder",type=Path)
    run(a.parse_args().folder,d.Card())
