"""Start a real-time exhibition. No network, video decoder or prerecorded race dependency."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np
import torch

from arena_runtime.broadcast import Stadium
from arena_runtime.desk import Desk
from arena_runtime.graphics import logo, label, gold, MINT, navy
from arena_runtime.registry import OUT, Registry
from arena_runtime.settings import Ticket
from arena_runtime.race import rerun, read_receipt
from arena_runtime.projection import Screen
from track import layers, pool_background


def loading(screen, status):
    im = np.full((1080,1920,3),navy,np.uint8)
    logo(im, "LIVE ARENA")
    label(im,status,960,535,46,gold,.5,"BlackItalic",1580)
    label(im,"THE IMPOSSIBLE OLYMPICS     /     DEVELOPMENT EXHIBITION",960,635,22,MINT,.5)
    screen.show(im)


def warm(screen):
    for k in range(5):
        loading(screen,f"Opening the stadium    {k+1} / 5")
        layers(k)
        if any(x[0]=="quit" for x in screen.events()):
            return False
    pool_background()
    return True


def dispatch(d, ui, screen, event):
    kind,*args = event
    if kind == "quit":
        d.close = True
        return
    if kind == "blur":
        d.blur()
        return
    if kind == "move":
        ui.cursor = tuple(args)
        return
    if d.error:
        d.error = ""
        return
    if kind == "key":
        if args[0] == "f" and d.screen != "choose":
            screen.toggle()
        else:
            if args[0]=="c" and d.screen=="results" and d.doc["applied"] and d.pair is None:
                loading(screen,"Repeating the schedule without audience cues…")
            d.key(*args)
    elif kind == "click":
        target = ui.target(*args)
        if target:
            if target[0] == "open":
                loading(screen,"Replaying every decision from reset…")
            if target[0] == "compare" and d.pair is None:
                loading(screen,"Repeating the schedule without audience cues…")
            d.act(*target)


def loop(d, ui, screen, timer=time.monotonic):
    """Render the current simulator time. Only redraw a still menu if it changes."""
    last = timer()
    dirty = True
    frame = None
    while not d.close:
        now = timer()
        prev = d.screen
        before = d.notice
        if prev == "score":
            d.score()
        else:
            d.tick(now-last)
        last = now
        dirty |= prev != d.screen or (before > 0 and not d.notice)
        if d.screen == "count":
            token = d.screen, int(10*d.timer)
        elif d.screen in ("live", "replay"):
            token = d.screen, d.ms
        else:
            token = d.screen
        for event in screen.events():
            state = d.screen
            try:
                # A queued click from a previous screen may never invoke an unseen button.
                dispatch(d,ui,screen,event)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,ArithmeticError) as e:
                if d.screen == "history":
                    d.error = "Receipt failed verification. Dismiss to return.    "+str(e)
                else:
                    d.error = str(e)
                    d.blur()
                print("Arena input:",e,file=sys.stderr)
            if d.screen != state:
                ui.regions = []
            dirty = True
        if d.close:
            break
        if dirty or token != frame:
            screen.show(ui.draw(d))
            dirty, frame = False, token
        # Keep input responsive at quarter speed. Sleeping never advances a
        # controller until the real display boundary has actually arrived.
        delay = .003 if d.screen in ("live","replay","count") else .015
        time.sleep(max(0., delay - (timer()-now)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fullscreen",action="store_true")
    p.add_argument("--library",type=Path,action="append",help="extra local library, may repeat")
    p.add_argument("--folder",type=Path,default=OUT/"receipts",help="receipt history")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ticket",type=Path,help="open this new race in the editor")
    group.add_argument("--receipt",type=Path,help="verify this saved race and open instant review")
    group.add_argument("--verify",type=Path,help="independent headless replay and exact check")
    group.add_argument("--list",action="store_true",help="print compatible checkpoint names")
    a = p.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    registry = Registry(a.library)
    if a.list:
        for name in registry.names:
            e = registry[name]
            print("\t".join((name,e.body,e.age,e.sense)))
        return
    if a.verify:
        receipt = read_receipt(a.verify)
        race = rerun(receipt,registry)
        print("Verified",a.verify.name, race.ms,"ms,",len(race.lanes),"lanes,",len(race.committed),"cues")
        return
    ticket = Ticket(**json.loads(a.ticket.read_text())) if a.ticket else None
    desk = Desk(registry,ticket,a.folder)
    screen = Screen(a.fullscreen)
    try:
        if not warm(screen):
            return
        if a.receipt:
            loading(screen,"Checking the saved race against the simulator…")
            desk.open_receipt(a.receipt)
        loop(desk, Stadium(registry),screen)
    finally:
        screen.close()


if __name__ == "__main__":
    main()
