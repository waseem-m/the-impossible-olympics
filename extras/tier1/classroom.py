"""Offline local classroom controls for the two new robustness studies."""
import argparse
import dataclasses
import json
from pathlib import Path
import secrets
from time import monotonic, sleep

import cv2 as cv
from arena_runtime.projection import Screen
from arena_runtime.graphics import button_image
from tier1.meet import ticket, Meet, ROLES, contests
from tier1.portable import available, manifest, FIRST
from tier1.stadium import (Director, RACES, ASK, name, subtitle, event, settings, EXPLAIN,
                           backdrop, strip, lower, title, fill, border, navy, white, gold,
                           colors, INK, HUSH, MINT, COLD, STEEL, layers, chip)


def cycle(items, current, step=1):
    return items[(items.index(current)+step) % len(items)]


class Studio:
    def __init__(self, t):
        self.t = t.check()
        self.race = None
        self.vote = self.focus = None
        self.state = "menu"
        self.active = True
        self.slow = False
        self.elapsed = 0.
        self.regions = []
        self.dirty = True
        self.review = False

    def menu(self):
        self.state = "menu"
        self.slow = False
        self.vote = self.focus = None
        self.review = False

    def config(self, k):
        t = self.t
        if k in ("left", "right"):
            games = [a for a, (study, arms) in ROLES.items() if study != "sd1" or t.body == "cat"]
            if all(manifest("running", t.body)[f"{s}-choice"] is None
                   for s in available("running", t.body)):
                games.remove("timing")
            game = cycle(games, t.game, 1 if k == "right" else -1)
            self.t = ticket(t.body, game, key=t.key)
            self.vote = None
        elif k in ("up", "down"):
            options = contests(t.game)
            self.t = dataclasses.replace(t, event=cycle(options, t.event, 1 if k == "down" else -1))
        elif k == "b":
            body = "biped" if t.body == "cat" else "cat"
            game = t.game if ROLES[t.game][0] != "sd1" else "jump"
            try:
                self.t = ticket(body, game, key=t.key)
            except ValueError:
                self.t = ticket(body, "schools", key=t.key)
            if self.t.game == game and t.event in contests(game):
                self.t = dataclasses.replace(self.t, event=t.event)
            self.vote = None
        elif k == "n":
            self.t = dataclasses.replace(t, key=FIRST+secrets.randbelow(70000000-FIRST))
        elif k == "t":
            family = ROLES[t.game][0]
            options = [s for s in available(family, t.body) if t.game != "timing" or
                       manifest(family, t.body)[f"{s}-choice"] is not None]
            self.t = dataclasses.replace(t, seed=cycle(options, t.seed))
        elif k in ("1", "2", "3"):
            self.vote = None if self.vote == int(k)-1 else int(k)-1
        elif k == "space":
            self.start()

    def start(self):
        self.race = Meet(self.t)
        self.film = Director(self.race)
        self.state = "count"
        self.slow = self.review = False
        self.focus = None
        self.elapsed = 0.

    def key(self, k):
        self.dirty = True
        if k in ("escape", "q"):
            if self.state == "menu":
                self.active = False
            else:
                self.menu()
        elif self.state == "menu":
            self.config(k)
        elif self.state == "result":
            if k == "space":
                self.start()
            elif k == "n":
                self.menu()
                self.config("n")
            elif k == "r":
                self.review = True
                self.slow = False
                self.focus = None
                self.state, self.elapsed = "race", 0.
        elif self.state != "count":
            if k == "space":
                self.state = "pause" if self.state == "race" else "race"
            elif k in ("1", "2", "3"):
                self.focus = None if self.focus == int(k)-1 else int(k)-1
            elif k == "s":
                self.slow = not self.slow
            elif self.review and k in ("left", "right"):
                self.elapsed = min(self.race.end, max(0, self.elapsed+(500 if k == "right" else -500)))
                self.state = "pause"
            elif not self.review and k in ("e", "m", "i", "l", "0"):
                self.race.change(dict(e=0, m=1, i=2, l=3).get(k))

    def tick(self, dt):
        if self.state in ("pause", "menu", "result"):
            return
        self.dirty = True
        self.elapsed += dt*1000*(.25 if self.slow else 1.)
        if self.state == "count":
            if self.elapsed < 2250:
                return
            self.state = "race"
            self.elapsed -= 2250
        if not self.review:
            self.race.advance(min(self.t.end, int(self.elapsed)))
        if self.elapsed >= self.race.end:
            self.state = "result"
            self.elapsed = self.race.end

    def click(self, x, y):
        if self.state in ("race", "pause"):
            if x < 279 and 397 <= y < 942:
                self.key(str(1+(y-396)//182))
            else:
                self.key("space")
        elif self.state == "result":
            self.key("r" if x < 960 else "q")
        elif self.state == "menu":
            for rect, k in self.regions:
                a, b, w, h = rect
                if a <= x < a+w and b <= y < b+h:
                    self.key(k)
                    break

    def control(self, im, text, rect, key, chosen=False):
        self.regions.append((rect, key))
        x, y, w, h = rect
        im[y:y+h, x:x+w] = button_image(text, rect, gold if chosen else STEEL,
                                        INK if chosen else white, 27, "BlackItalic")

    def lobby(self):
        self.regions.clear()
        t = self.t
        k = 4 if t.running else 0
        im = backdrop(k)
        strip(im, t, "SETUP", clock=False)
        fill(im, 0, 263, 1920, 137, navy)
        title(im, ASK[t.game], 57, 332, 53, white, face="BlackItalic", width=1610)
        chip(im, subtitle(t).upper(), 1650, 303, 27, gold, navy, 217)
        fill(im, 0, 400, 1920, 582, HUSH)
        x = 57
        for y, label, text, k in (
            (446, "BODY     B", subtitle(t), "b"),
            (560, "RACE     LEFT / RIGHT", RACES[t.game], "right"),
            (674, "CONDITIONS     UP / DOWN", event(t), "down"),
            (788, "TRAINING BLOCK     T", str(t.seed), "t")
        ):
            title(im, label, x, y, 20, COLD)
            self.control(im, text, (x, y+17, 642, 64), k)
        self.control(im, "N    Random start", (x, 895, 642, 64), "n")
        title(im, "WHO WILL WIN?     PICK A LANE", 806, 448, 24, MINT)
        title(im, settings(t), 1860, 448, 23, white, 1.)
        for i, role in enumerate(ROLES[t.game][1]):
            y, col = 491+118*i, colors[i]
            rect = 803, y, 1058, 99
            self.regions.append((rect, str(i+1)))
            fill(im, *rect, STEEL if self.vote == i else navy)
            fill(im, 804, y, 7, rect[-1], col)
            title(im, f"{i+1}   {name(t, role)}", 840, y+49, 36, col, face="BlackItalic", width=305)
            desc = EXPLAIN.get(role, "Unchanged earlier policy")
            title(im, desc, 1197, y+49, 27, white, width=534)
            if self.vote == i:
                border(im, *rect, col, 3)
                title(im, "PICK", 1824, y+49, 23, gold, 1.)
        self.control(im, "SPACE     Start race", (803, 866, 1058, 93), "space", True)
        lower(im, "Choose a body, race and course.     1–3   Vote       F   Full screen       Esc   Exit",
              "Live simulation")
        return im

    def frame(self):
        self.dirty = False
        if self.state == "menu":
            return self.lobby()
        if self.state == "result":
            return self.film.score(self.vote)
        if self.state == "count":
            im = self.film.frame(0, "GET READY", self.vote, caption=(ASK[self.t.game], "Predict the winner"))
            chip(im, str(3-int(self.elapsed//750)), 853, 151, 96, gold, navy, 214)
            return im
        status = ("PAUSED" if self.state == "pause" else "REPLAY" if self.review else "LIVE")
        if self.slow:
            status += "    ¼×"
        caption = (("Left / Right   Seek 0.5 s       S   Slow       1–3   Detail       Space   Pause       Q   Menu",
                    "Replay controls") if self.review else None)
        return self.film.frame(int(self.elapsed), status, self.vote, self.focus, caption)


def play(studio, fullscreen):
    # Load the five texture sets before the first starting gun. Never block on I/O mid-race.
    for i in range(5):
        layers(i)
    screen = Screen(fullscreen)
    previous = monotonic()
    try:
        while studio.active:
            start = monotonic()
            for msg in screen.events():
                if msg[0] == "quit":
                    return
                if msg[0] == "key" and msg[1] == "f":
                    screen.toggle()
                    studio.dirty = True
                elif msg[0] == "key":
                    studio.key(msg[1])
                elif msg[0] == "click":
                    studio.click(*msg[1:])
            studio.tick(min(.12, start-previous))
            previous = start
            if studio.dirty:
                screen.show(studio.frame())
            sleep(max(.001, .02-(monotonic()-start)))
    finally:
        screen.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--body", choices=("cat", "biped"), default="cat")
    p.add_argument("--game", choices=ROLES, default="schools")
    p.add_argument("--event")
    p.add_argument("--block", type=int)
    p.add_argument("--key", type=int, default=FIRST)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--verify", action="store_true", help="Run this ticket twice without opening a window")
    p.add_argument("--preview", type=Path)
    a = p.parse_args()
    t = ticket(a.body, a.game, a.event, a.block, a.key)
    if a.verify:
        r = Meet(t)
        r.advance(t.end)
        print(json.dumps(r.certify(), sort_keys=True))
    elif a.preview:
        if a.preview.exists():
            raise FileExistsError(a.preview)
        if not cv.imwrite(str(a.preview), Studio(t).frame()):
            raise RuntimeError("Could not save preview")
    else:
        play(Studio(t), a.fullscreen)


if __name__ == "__main__":
    main()
