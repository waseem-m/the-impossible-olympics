"""Presentation controller. The headless tests use the same clock and event handlers."""

import json
import secrets
from time import time_ns
import numpy as np
from meet import Heat, recorded, check_replay, create, CUP, PILOT_MODES, LEVELS, BASE, REFERENCE, LIVE_LENGTHS
from track import Track

TABS = ("Shuffle", "Crowd control", "Relay", "Hurdles", "Qualifier", "Swimmer", "Biped")
HINTS = {
    "Shuffle": "A fresh start and a secret sequence of physics changes. Who keeps their stride?",
    "Crowd control": "Let the audience call the conditions. Press 1, 2 or 3 at any time. Press 0 for Earth.",
    "Relay": "Atlas and Jolt exchange controllers at 4 s and 8 s. Press J, K or L to take over.",
    "Hurdles": "Seven physical barriers. The runners have never seen them. Count the clean clears.",
    "Swimmer": "One swimmer at three stages of training. The gold cross tracks its center of mass.",
    "Biped": "One walker at three stages of training. A fall ends that lane. Watch the feet.",
    "Partner": "Right policy fixed. Left trained with 1× or 2× starting noise. Racing uses no noise.",
    "Legs": "Purple uses one controller twice. Each copy sees its own leg, the torso and the clock.",
    "Cup": "The five Stage 2.7 races, simulated live. Each race awards 3, 2 and 1 points.",
}


class Show:
    def __init__(self, mode="Shuffle", key=None, logs=BASE / "logs", replay=None, seconds=REFERENCE):
        self.variants = dict.fromkeys(PILOT_MODES, False)
        self.seconds = seconds
        self.key = secrets.randbelow(900000) + 100000 if key is None else key
        self.logs = logs
        self.standings = {}
        self.show_ghosts = True
        self.warning = ""
        self.help = False
        self.enter = None
        self.hover = (-1, -1)
        self.targets = []
        self.quit = False
        self.fullscreen = False
        self.heat = None
        self.latest = None
        self.load(mode, replay)

    def load(self, mode, replay=None):
        if self.heat is not None:
            self.heat.close()
        self.reference = replay
        if replay is not None:
            self.heat = recorded(replay)
            self.seconds = self.heat.plan.seconds
            if self.heat.pilot:
                self.variants[self.heat.plan.mode] = self.heat.plan.variant
        else:
            self.heat = Heat(create(mode, self.key, self.variants.get(mode, False), self.seconds))
        self.points = self.standings.setdefault(self.seconds, {})
        self.phase = "ready"
        self.time_left = 0.0
        self.elapsed = 0.0
        self.slow = False
        self.track = Track()
        self.pct = list(LEVELS[3])
        self.call = None
        self.enter = None
        self.warning = ""
        self.help = False
        self.targets.clear()

    @property
    def mode(self):
        return self.heat.plan.mode

    @property
    def tab(self):
        if self.mode in ("Legs", "Partner"):
            return TABS.index("Biped")
        return 4 if self.heat.cup else TABS.index(self.mode)

    @property
    def total(self):
        return np.sum(list(self.points.values()), axis=0) if self.points else np.zeros(3)

    def advance(self, delta):
        if self.help or self.enter is not None:
            return
        if self.phase == "count":
            self.time_left -= delta
            if self.time_left > 0:
                return
            delta = -self.time_left
            self.phase = "live"
        if self.phase != "live":
            return
        self.elapsed += delta * (0.5 if self.slow else 1)
        self.heat.run_to(self.elapsed)
        if self.heat.finished:
            self.finish()

    def finish(self):
        self.phase = "end"
        result = self.heat.result()
        if self.reference is not None:
            try:
                check_replay(self.reference, result)
            except (ValueError, KeyError) as error:
                self.warning = "Replay verification failed. No points awarded. Check the saved file."
                print(self.warning, error, flush=True)
            self.latest = self.reference
            return
        self.latest = result
        if self.heat.cup:
            self.points[self.mode] = result["points"]
        if self.logs is not None:
            path = self.logs / f"{time_ns()}-{self.mode.replace(' ','_')}-{self.heat.plan.key}.json"
            try:
                self.logs.mkdir(parents=True, exist_ok=True)
                with path.open("x") as f:
                    json.dump(result, f, indent=1, allow_nan=False)
                print("Saved", path, flush=True)
            except OSError as error:
                self.warning = "Could not save this heat. R still replays it in memory."
                print(error, flush=True)

    def start(self):
        self.phase = "count"
        self.time_left = 3.0

    def next(self):
        if self.heat.cup:
            idx = (CUP.index(self.mode) + 1) % len(CUP)
            if len(self.points) == len(CUP):
                self.points.clear()
                idx = 0
            self.load(CUP[idx])
        else:
            self.key = secrets.randbelow(900000) + 100000
            self.load(self.mode)

    def click(self, x, y):
        for x0, y0, w, h, key in reversed(self.targets):
            if x0 <= x < x0 + w and y0 <= y < y0 + h:
                self.keypress(key)
                return

    def keypress(self, k):
        h = self.heat
        if self.enter is not None:
            if k == "escape":
                self.enter = None
            elif k == "backspace":
                self.enter = self.enter[:-1]
            elif k == "space" and self.enter:
                self.key = int(self.enter)
                self.load(self.mode)
            elif k.isnumeric() and len(k) == 1 and len(self.enter) < 8:
                self.enter += k
            return
        if k == "q":
            self.quit = True
        elif k == "f":
            self.fullscreen = True
        elif k in ("h", "?", "/") or (self.help and k in ("escape", "space")):
            self.help = not self.help
        elif self.help:
            return
        elif k == "escape":
            if self.phase == "ready" and self.reference is None:
                self.quit = True
            else:
                self.load(self.mode)
        elif k == "space":
            if self.phase == "ready":
                self.start()
            elif self.phase == "count":
                self.phase = "live"
            elif self.phase == "paused":
                self.phase = "live"
            elif self.phase == "live":
                self.phase = "paused"
            elif self.phase == "end":
                self.next()
        elif k == "d" and self.phase in ("live", "paused") and h.all_down:
            # Only the idle scoreboard clock remains. No surviving lane can be skipped.
            h.run_to(self.seconds)
            self.elapsed = h.seconds
            self.finish()
        elif k == "." and self.phase == "paused":
            h.run_to(h.seconds + (h.dt if h.pilot else 0.05))
            self.elapsed = h.seconds
            if h.finished:
                self.finish()
        elif k == "t":
            self.slow = not self.slow
        elif k == "g" and h.ghosts:
            self.show_ghosts = not self.show_ghosts
        elif k == "r" and self.phase == "end":
            self.load(self.mode, self.latest)
            self.start()
        elif k == "n" and self.phase in ("ready", "end"):
            self.next()
        elif (k in ("[", "]") or k.startswith("length-")) and self.phase in ("ready", "end"):
            if self.seconds == REFERENCE:
                return
            if k.startswith("length-"):
                duration = int(k[7:])
            else:
                idx = LIVE_LENGTHS.index(self.seconds) + (1 if k == "]" else -1)
                duration = LIVE_LENGTHS[idx % len(LIVE_LENGTHS)]
            if duration in LIVE_LENGTHS and self.seconds != duration:
                self.seconds = duration
                self.load(self.mode)
        elif (k == "p" and self.phase in ("ready", "end") and self.seconds != REFERENCE
              and self.mode in ("Biped", "Legs", "Partner")):
            self.load("Biped" if self.mode == "Partner" else "Partner")
        elif (k == "l" and self.phase in ("ready", "end") and self.seconds != REFERENCE
              and self.mode in ("Biped", "Legs")):
            self.load("Legs" if self.mode == "Biped" else "Biped")
        elif k == "v" and h.pilot and self.phase in ("ready", "end"):
            self.variants[self.mode] = not h.plan.variant
            self.load(self.mode)
        elif k == "s" and not h.cup and self.phase in ("ready", "end"):
            self.enter = ""
        elif self.phase in ("ready", "end") and (k.startswith("tab") or k in ("left", "right")):
            idx = (
                int(k[3:])
                if k.startswith("tab")
                else (self.tab + (1 if k == "right" else -1)) % len(TABS)
            )
            if idx == 4 and self.tab == 4:
                self.next()
            else:
                self.load(TABS[idx])
        elif h.interactive and self.phase != "end":
            if k in ("0", "1", "2", "3"):
                w = int(k)
                if h.issue("physics", w, self.pct[w - 1] if w else 100):
                    self.call = w
            elif k == "a":
                if h.issue("release"):
                    self.call = None
            elif k in ("-", "=", "+"):
                w = h.world if self.call is None else self.call
                if w != 0:
                    val = (h.percent if self.call is None else self.pct[w - 1]) + (
                        -5 if k == "-" else 5
                    )
                    self.pct[w - 1] = min(100, max(5, val))
                    if h.issue("physics", w, self.pct[w - 1]):
                        self.call = w
            elif k in ("j", "k", "l"):
                h.issue("swap", *{"j": (0, 1), "k": (1, 2), "l": (0, 2)}[k])

    def close(self):
        self.heat.close()
