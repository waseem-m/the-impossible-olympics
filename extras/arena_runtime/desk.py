"""Classroom controls. Everything that affects the physics goes through Ticket or Race."""
from dataclasses import replace
from pathlib import Path
import secrets

from arena_runtime.race import FRAME, Race, save, read_receipt
from arena_runtime.registry import OUT, Registry
from arena_runtime.settings import (Ticket, Physics, DEFAULT, BOUNDS, PRESETS,
                                    DURATIONS, GROUND, WATER, NIGHT, random_key)
from arena_runtime.timeline import Timeline, jump_time
from arena_runtime.comparison import remove_crowd
from arena_runtime.challenges import arena_cards, available

SUGGESTED = {
    "earth": ("Blitz", "Stride", "Spring"),
    "moon": ("Atlas", "Orbit", "Jolt"),
    "ice": ("Blitz", "Glide", "Flux"),
    "leg": ("Atlas", "Relay", "Jolt"),
    "mix": ("Tempo", "Switch", "Flux"),
    "hurdles": ("Vault", "Gauge", "Leap"),
    "pool": ("Point", "Centre", "Surge"),
}
GROUND_CUES = (
    ("Moon", NIGHT[1]), ("Ice", NIGHT[2]), ("Weak leg", NIGHT[3]),
    ("Push back", -150), ("Push ahead", 150),
)
WATER_CUES = (
    ("Thin", Physics(density=60)), ("Syrup", Physics(viscosity=240)),
    ("Against", Physics(current=-70)), ("With flow", Physics(current=70)),
)
PAGE = 12


def cycle(options, value, delta=1):
    return options[(options.index(value) + delta) % len(options)]


def bound(value, lo, hi):
    return min(max(value, lo), hi)


class Desk:
    def __init__(self, registry=None, ticket=None, folder=OUT/"receipts"):
        self.registry = registry or Registry()
        self.ticket = (ticket or Ticket(key=random_key())).check(self.registry)
        self.folder = Path(folder)
        self.screen = "home"
        self.vote = None
        self.tail = 0.
        self.timer = 0.
        self.film = self.doc = self.saved = None
        self.pair = self.compare_lane = None
        self.focus = None
        self.speed = 1.
        self.message = ""
        self.notice = 0.
        self.error = ""
        self.original = None
        self.page = 0
        self.close = False
        self.cohorts = available(self.registry)
        self.student = next(iter(self.cohorts), None)
        self.challenge = None

    @property
    def cards(self):
        return arena_cards() + self.cohorts.get(self.student, ())

    @property
    def race(self):
        return self.film.race

    @property
    def cues(self):
        return WATER_CUES if self.ticket.pool else GROUND_CUES

    @property
    def keys(self):
        return WATER if self.ticket.pool else GROUND

    @property
    def ms(self):
        return self.cursor if self.screen in ("replay", "review") else self.race.ms

    @property
    def review_end(self):
        return self.race.ms if self.compare_lane is None else self.pair.end

    def note(self, message, seconds=2.5):
        self.message = str(message)
        self.notice = seconds

    def set_ticket(self, **opts):
        self.ticket = replace(self.ticket, **opts).check(self.registry)
        self.vote = None

    def event(self, name):
        opts = dict(event=name, plan=(), barriers=False, heights=(), first_cm=0, gap_cm=0)
        # Preserve hand-picked entrants between compatible events. Only switch
        # a preset lineup automatically when it is still the suggested one.
        if self.ticket.pool != (name == "pool") or self.ticket.names == SUGGESTED[self.ticket.event]:
            opts["names"] = SUGGESTED[name]
        if self.ticket.pool != (name == "pool"):
            opts["physics"] = DEFAULT
        self.set_ticket(**opts)

    def duration(self, delta):
        seconds = cycle(DURATIONS, self.ticket.seconds, delta)
        # Preserve authored absolute cue times. Warn if any fall outside the new clock.
        plan = tuple((t, p) for t, p in self.ticket.plan if t < seconds * 1000)
        if len(plan) < len(self.ticket.plan):
            self.note("Cues beyond the new finish were removed")
        event = self.ticket.event
        if self.ticket.plan and not plan and event not in ("earth","pool","hurdles"):
            # An empty plan on Moon, Butter, Sleepy or Medley would silently
            # turn the preset changes back on. Keep just the opening conditions.
            event = "earth"
        self.set_ticket(seconds=seconds, plan=plan, event=event)

    def choose(self, index):
        self.screen, self.seat = "choose", index
        self.query, self.filter, self.page = "", "all", 0

    def matches(self):
        names = self.registry.compatible(self.ticket.pool)
        q = self.query.lower()
        def ok(e):
            if self.filter == "academy" and e.mode != "academy":
                return False
            if self.filter == "current" and e.age != "Current":
                return False
            if self.filter in ("cat", "walk") and self.filter != e.body:
                return False
            return q in " ".join((e.title, e.body, e.group, e.age, e.sense)).lower()
        return [n for n in names if ok(self.registry[n])]

    def select(self, name):
        lineup = list(self.ticket.names)
        if name is None:
            if len(lineup) <= 1 or self.seat >= len(lineup):
                return
            del lineup[self.seat]
        elif self.seat == len(lineup):
            lineup.append(name)
        else:
            lineup[self.seat] = name
        self.set_ticket(names=tuple(lineup))
        self.screen = "home"

    def draft(self):
        self.screen = "grid"
        self.band = self.ticket.level
        self.gap, self.first = self.ticket.gap_cm, self.ticket.first_cm
        self.heights = list(self.ticket.heights)
        self.barrier = self.ticket.hurdles

    def proposed(self):
        t = self.ticket
        if not self.barrier:
            return replace(t, event="earth" if t.event == "hurdles" else t.event,
                           barriers=False, heights=(), gap_cm=0, first_cm=0)
        return replace(t, level=self.band, barriers=t.event != "hurdles", first_cm=self.first,
                       heights=tuple(self.heights), gap_cm=self.gap)

    def physics(self, source):
        self.origin = source
        self.inserting = False
        if source == "race":
            self.power = self.race.active
        elif source == "sequence":
            self.power = self.cuesheet[self.mark][1]
        else:
            self.power = self.ticket.physics
        self.screen = "power"

    def sequence(self):
        self.cuesheet = list(self.ticket.schedule())
        self.mark = 0
        self.screen = "sequence"

    def add_cue(self):
        i = self.mark
        ms, level = self.cuesheet[i]
        hi = self.cuesheet[i + 1][0] if i + 1 < len(self.cuesheet) else self.ticket.end
        if hi - ms < 400:
            self.note("Move the neighbouring cue first")
            return
        self.mark += 1
        self.cuesheet.insert(self.mark, (ms + (hi - ms) // 400 * 200, level))
        self.physics("sequence")
        self.inserting = True

    def start(self):
        self.film = Timeline(Race(self.ticket, self.registry))
        self.reset_view()
        self.screen, self.timer = "count", 3.

    def reset_view(self):
        self.doc = self.saved = None
        self.pair = self.compare_lane = None
        self.speed, self.notice, self.tail = 1., 0., 0.
        self.cursor, self.focus = 0, None

    def open_receipt(self, file):
        doc = read_receipt(file)
        film = Timeline.replay(doc, self.registry)
        self.reset_view()
        self.film, self.ticket = film, film.race.ticket
        self.doc, self.saved = doc, Path(file)
        self.vote = None
        self.screen = "results"
        self.note("Verified from reset • all commands and poses matched", 5.)

    def apply(self, item=None):
        if self.screen not in ("live", "paused", "power"):
            return
        if self.race.ms > self.ticket.end - self.race.quantum:
            self.note("Final commands are already in flight")
            return
        if isinstance(item, int):
            t = self.film.intervene(push=item)
            caption = f"{item:+d} N for 0.20 s"
        else:
            t = self.film.intervene(item)
            caption = "Schedule restored" if item is None else "Manual physics"
        self.note(f"{caption}    /    {t/1000:.2f} s", 1.6)

    def score(self):
        if self.doc is not None or not self.race.done:
            return
        self.doc = self.race.receipt()
        self.notice = 0.
        try:
            self.saved = save(self.race, self.folder)
        except OSError as exc:
            self.note("Receipt could not be saved • " + str(exc), 12.)
        self.screen = "results"

    def watch(self, start=0, focus=None, speed=1., comparison=False):
        self.focus = focus
        self.compare_lane = (self.vote or 0) if comparison else None
        self.cursor = bound(int(start // FRAME) * FRAME, 0, self.review_end)
        self.screen, self.speed, self.tail = "replay", speed, 0.
        self.notice = 0.

    def step(self, count=1):
        if self.screen in ("replay", "review"):
            self.cursor = bound(self.cursor + count * FRAME, 0, self.review_end)
            self.screen = "review"
        elif self.screen == "paused" and count == 1:
            self.film.advance()
            if self.race.done:
                self.screen = "score"

    def tick(self, elapsed):
        """Wall time drives display frames. Discard long desktop stalls, never skip physics."""
        sec = bound(elapsed, 0., .25)
        self.notice = max(0., self.notice - sec)
        if self.screen == "count":
            self.timer -= sec
            if self.timer > 0:
                return
            self.screen = "live"
            sec = -self.timer
        if self.screen not in ("live", "replay"):
            self.tail = 0.
            return
        self.tail += sec * 1000 * self.speed
        # A review may also show the authentic intermediate 10 ms pose.
        # Ten is a multiple of every native substep in the catalog.
        quantum = 10 if self.screen == "replay" and self.speed < 1 else FRAME
        while self.tail + 1e-8 >= quantum:
            self.tail -= quantum
            if self.screen == "live":
                self.film.advance()
                if self.race.done:
                    self.screen = "score"
                    return
            else:
                self.cursor = min(self.review_end, self.cursor + quantum)
                if self.cursor == self.review_end:
                    self.screen = "review"
                    return

    def escape(self):
        s = self.screen
        if s == "challenges":
            self.student = self.original_student
        if s in ("choose", "startkey", "grid", "sequence", "results", "history", "challenges"):
            self.screen, self.notice = "home", 0.
        elif s == "help":
            self.screen = self.original
        elif s == "power":
            if self.inserting:
                self.cuesheet.pop(self.mark)
                self.mark -= 1
            self.screen = "paused" if self.origin == "race" else self.origin
        elif s in ("replay", "review"):
            self.screen = "results"
        elif s in ("live", "count"):
            self.screen = "paused"
        elif s == "paused":
            self.screen = "confirm"
        elif s == "confirm":
            self.screen = "paused"
        elif s == "home":
            self.close = True

    def act(self, action, *args):
        """One action vocabulary for buttons, keyboard, and reproducible UI tests."""
        a = args[0] if args else None
        t, s = self.ticket, self.screen
        self.notice = 0.
        if action == "back":
            self.escape()
        elif action == "help":
            self.original = {"live":"paused", "count":"paused", "replay":"review"}.get(s, s)
            self.screen = "help"
        elif s == "home":
            if action == "challenges":
                self.original_student = self.student
                self.screen = "challenges"
            elif action == "event":
                self.event(a)
            elif action == "duration":
                self.duration(a)
            elif action == "lineup":
                self.set_ticket(names=SUGGESTED[t.event])
            elif action == "select":
                self.choose(a)
            elif action == "vote":
                self.vote = None if self.vote == a else a
            elif action == "power":
                self.physics(s)
            elif action == "sequence":
                self.sequence()
            elif action == "grid":
                self.draft()
            elif action == "key":
                self.screen, self.digits = "startkey", ""
            elif action == "random":
                self.set_ticket(key=random_key())
            elif action == "surprise":
                self.event(secrets.choice(PRESETS))
                picks = secrets.SystemRandom().sample(self.registry.compatible(self.ticket.pool), 3)
                self.set_ticket(names=tuple(picks), key=random_key(), physics=DEFAULT)
            elif action == "history":
                self.files = sorted(self.folder.glob("*.json"), reverse=True)
                self.screen, self.page = "history", 0
            elif action == "start":
                self.start()
        elif s == "challenges":
            if action == "student" and self.cohorts:
                self.student = cycle(tuple(self.cohorts), self.student, a)
            elif action == "load" and 0 <= a < len(self.cards):
                card = self.cards[a]
                if card is not None:
                    self.ticket = card.ticket.check(self.registry)
                    self.vote = None
                    self.challenge = card
                    self.screen = "home"
        elif s == "history":
            if action == "page":
                self.page = bound(self.page + a, 0, max(0, (len(self.files)-1)//6))
            elif action == "open":
                self.open_receipt(self.files[a])
        elif s == "startkey":
            if action == "apply":
                if self.digits:
                    self.set_ticket(key=int(self.digits))
                self.screen = "home"
            elif action == "del":
                self.digits = self.digits[:-1]
            elif action == "digit":
                self.digits = (self.digits + str(a))[:8]
        elif s == "choose":
            if action == "page":
                self.page = bound(self.page + a, 0, max(0, (len(self.matches())-1)//PAGE))
            elif action == "filter":
                self.page, self.filter = 0, a
            elif action == "search":
                self.page, self.query = 0, (self.query+a)[:30]
            elif action == "reset":
                self.page, self.query = 0, ""
            elif action == "del":
                self.page, self.query = 0, self.query[:-1]
            elif action == "pick":
                self.select(a)
        elif s == "grid":
            if action == "toggle":
                self.barrier = not self.barrier
            elif action == "band":
                self.barrier, self.band, self.heights = True, a, []
            elif action == "layout":
                self.gap, self.first, self.heights = 0, 0, []
            elif action == "cm":
                self.barrier = True
                if not self.heights:
                    self.heights = [round(h*100) for _, h in self.proposed().course()[:7]]
                self.heights[a] = bound(self.heights[a]+args[1], 5, 55)
            elif action in ("first", "gap"):
                self.barrier = True
                bars = self.proposed().course()
                if action == "first":
                    self.first = bound(round(bars[0][0]*100) + a, 500, 1400)
                else:
                    effective = self.gap or 1000
                    self.gap = bound(effective+a, 600, 1400)
            elif action == "apply":
                self.ticket = self.proposed()
                self.vote, self.screen = None, "home"
        elif s == "power":
            if action == "adjust":
                v = bound(getattr(self.power, a)+args[1], *BOUNDS[a])
                self.power = replace(self.power, **{a:v})
            elif action == "value":
                self.power = replace(self.power, **{a:args[1]})
            elif action == "preset":
                self.power = a
            elif action == "apply":
                if self.origin == "home":
                    self.set_ticket(physics=self.power)
                    self.screen = "home"
                elif self.origin == "sequence":
                    self.cuesheet[self.mark] = self.cuesheet[self.mark][0], self.power
                    self.screen = "sequence"
                else:
                    self.apply(self.power)
                    self.screen = "paused"
        elif s == "sequence":
            if action == "pivot":
                self.mark = bound(self.mark + a, 0, len(self.cuesheet)-1)
            elif action == "insert":
                self.add_cue()
            elif action == "cut" and self.mark:
                self.cuesheet.pop(self.mark)
                self.mark -= 1
            elif action == "time" and self.mark:
                j = self.mark
                stop = self.cuesheet[j+1][0] if j+1 < len(self.cuesheet) else t.end
                ms, p = self.cuesheet[j]
                self.cuesheet[j] = (bound(ms+a, self.cuesheet[j-1][0]+200, stop-200), p)
            elif action == "power":
                self.physics("sequence")
            elif action == "stock":
                self.set_ticket(plan=(), physics=DEFAULT)
                self.screen = "home"
            elif action == "apply":
                # A single custom level on a scheduled event must disable its
                # preset rather than restoring the automatic changes.
                opts = dict(physics=self.cuesheet[0][1], plan=tuple(self.cuesheet[1:]))
                if len(self.cuesheet) == 1 and t.event not in ("earth","hurdles","pool"):
                    opts["event"] = "earth"
                self.set_ticket(**opts)
                self.screen = "home"
        elif s == "count":
            if action == "pause":
                self.screen = "paused"
        elif s in ("live", "paused", "review", "replay"):
            if action == "pause":
                self.screen = {"live":"paused", "paused":"live",
                               "replay":"review", "review":"replay"}[s]
                if self.screen == "replay" and self.cursor >= self.review_end:
                    self.cursor = 0
            elif action == "speed":
                self.speed = .25 if self.speed == 1. else 1.
            elif action == "step":
                self.step(a)
            elif action == "focus":
                if self.compare_lane is not None:
                    self.compare_lane = a
                else:
                    self.focus = None if self.focus == a else a
            elif action == "jump" and self.compare_lane is not None:
                self.cursor = max(0, self.pair.cues[a]-1000)
                self.screen = "replay"
            elif action == "seek" and s in ("review", "replay"):
                self.cursor = bound(round(a * self.review_end/FRAME)*FRAME, 0, self.review_end)
                self.screen = "review"
            elif s in ("live", "paused"):
                if action == "cue":
                    self.apply(a)
                elif action == "power":
                    self.physics("race")
                elif action == "leave":
                    self.screen = "confirm"
        elif s == "confirm":
            if action == "discard":
                self.screen = "home"
                self.film = None
        elif s == "results":
            if action == "compare" and self.doc["applied"]:
                if self.pair is None:
                    self.pair = remove_crowd(self.film)
                self.watch(max(0,self.pair.cues[0]-1200),comparison=True)
            elif action == "full":
                self.watch()
            elif action == "finish":
                self.watch(self.race.ms-2400, speed=.25)
            elif action == "inspect":
                lane = self.race.lanes[a]
                t = jump_time(self.doc["lanes"][a], lane.dt)
                self.watch(t-1200, a, .25)
            elif action == "again":
                self.start()
            elif action == "random":
                self.set_ticket(key=random_key())
                self.screen = "home"

    def key(self, k):
        s = self.screen
        if k == "escape":
            self.act("back")
        elif s == "choose":
            if k in ("left", "right"):
                self.act("page", 1 if k == "right" else -1)
            elif k == "backspace":
                self.act("del")
            elif k == "space":
                self.act("search"," ")
            elif len(k) == 1 and (k.isalnum() or k in ".+-_"):
                self.act("search", k)
        elif s == "startkey":
            if k in ("backspace","space"):
                self.act("del" if k == "backspace" else "apply")
            elif len(k) == 1 and k.isdigit():
                self.act("digit", k)
        elif s == "challenges":
            if k in ("left","right"):
                self.act("student",1 if k=="right" else -1)
            elif k in ("1","2","3","4","5","6","7"):
                self.act("load",int(k)-1)
        elif s == "home":
            if k == "q":
                self.act("challenges")
            elif k in ("left","right"):
                self.act("event", cycle(PRESETS,self.ticket.event,1 if k=="right" else -1))
            elif k in ("1","2","3") and int(k) <= len(self.ticket.names):
                self.act("vote",int(k)-1)
            elif k in ("r","s","p","e","h","space"):
                self.act(dict(r="random",s="surprise",p="power",e="key",h="help",space="start")[k])
        elif s == "help" and k in ("space","h"):
            self.escape()
        elif s in ("power", "grid", "sequence") and k == "space":
            self.act("apply")
        elif s in ("count","live","paused","replay","review"):
            if k in ("space","s","h"):
                self.act(dict(space="pause",s="speed",h="help")[k])
            elif k in ("right","left"):
                self.act("step",1 if k=="right" else -1)
            elif k in ("1","2","3") and int(k) <= len(self.race.lanes):
                self.act("focus",int(k)-1)
            elif s in ("live","paused"):
                if k == "p":
                    self.act("power")
                elif k == "0":
                    self.act("cue",None)
                elif k in ("g","i","d","a","b"):
                    i = ("g","i","d","a","b").index(k)
                    if i < len(self.cues):
                        self.act("cue",self.cues[i][1])
        elif s == "results" and k in ("space","r","s","c"):
            self.act(dict(space="full", r="again",s="finish",c="compare")[k])

    def blur(self):
        self.screen = {"count":"paused","live":"paused","replay":"review"}.get(self.screen,self.screen)
