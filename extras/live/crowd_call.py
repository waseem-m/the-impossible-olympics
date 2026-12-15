"""Development exhibition. Let the room choose an unseen bar on the approach.

A choice is valid only if an independent rerun with the new course reproduces
the complete history up to the pause. Only the 20 s event has seven unique
physical heights. Endurance demos repeat the layout, so they exclude voting.
"""
from dataclasses import asdict, replace
import math
import numpy as np

from approach_states import state
from course_card import PRESETS
from extra_meet import Race, plain
from lens_extra import typefit as txt, navy, white, COLD, gold, slash, MINT

TRIGGER = 5.2
DISCLOSURE = 3.6
BUTTONS = ("l", "m", "h", "space")


class DifferentPrefix(ValueError):
    """A change could have affected the already displayed part of a race."""


def eligible(ticket):
    return ticket.bars and ticket.seconds == 20


def same_prefix(before, after):
    if (before.rows != after.rows or before.decisions != after.decisions
            or before.clock != after.clock or before.timeline != after.timeline):
        raise DifferentPrefix("Race identity changed")
    for a, b in zip(before.lanes, after.lanes, strict=True):
        # The digest covers each command, delivered motor inputs, position and
        # velocity at every decision. q also includes every solver substep.
        if (a.digest.digest() != b.digest.digest() or a.done != b.done
                or a.e.t != b.e.t or a.e.next != b.e.next
                or a.e.passed != b.e.passed or a.e.hits != b.e.hits
                or not np.array_equal(a.q, b.q)
                or not np.array_equal(a.actions, b.actions)
                or not np.array_equal(a.obs, b.obs)
                or not np.array_equal(state(a.e), state(b.e))):
            raise DifferentPrefix("A previously displayed state would change")


def hidden(race, index):
    """Reject even a brief prior reading, including a runner who has since fallen."""
    return all(lane.mask[index][0] - max(lane.trace) > DISCLOSURE
               and lane.e.next <= index and index not in lane.e.hits
               and index not in lane.e.passed for lane in race.lanes)


def changed(ticket, row, index, cm):
    if type(cm) is not int or not 5 <= cm <= 55:
        raise ValueError("Choose a whole number of centimetres between 5 and 55")
    if ticket.lab:
        if ticket.bar - 1 != index:
            raise ValueError("Only the chosen test bar can change")
        return replace(ticket, middle_cm=cm)
    layout = [round(h*100) for _, h in row.mask]
    layout[index] = cm
    return replace(ticket, layout=tuple(layout))


class Vote:
    """Pause on the first decision boundary inside 5.2 m, before disclosure."""
    def __init__(self, ticket):
        if not eligible(ticket):
            raise ValueError("Choose a 20-second hurdle race")
        self.start = ticket
        self.queue = [ticket.bar-1] if ticket.lab else list(range(7))
        self.history = []
        self.waiting = False
        self.message = ""
        self.selected = None
        self.gap = None
        self.time = -100.

    def advance(self, race, until):
        if self.waiting:
            return race.clock
        until = min(float(until), race.ticket.seconds)
        if until < race.clock - 1.e-7:
            raise ValueError("The audience cannot rewind live time")
        steps = min(race.n, math.ceil(until/race.dt-1.e-9))
        # Stop even on a slow display or a single large call to advance().
        # An ordinary frame can show a substep inside the last decision.
        while self.queue and race.decisions < steps:
            tick = min(until, (race.decisions+1)*race.dt)
            race.advance(tick)
            live = [lane for lane in race.lanes if not lane.done]
            if not live:
                self.queue.clear()
                break
            index = self.queue[0]
            gap = min(l.mask[index][0]-l.e.x for l in live)
            if gap > TRIGGER:
                continue
            if not hidden(race, index):
                self.queue.pop(0)
                self.message = "Too late to change this bar. Original height kept."
                self.time = race.clock
                continue
            self.gap = gap
            self.waiting = True
            self.selected = (race.ticket.middle_cm if race.ticket.lab else
                             round(live[0].mask[index][1]*100))
            # If the target lay between two decisions, display the current
            # physical state at the end of the decision we just inspected.
            now = min(race.ticket.seconds, race.decisions*race.dt)
            race.advance(now)
            return now
        race.advance(until)
        return until

    def confirm(self, race):
        if not self.waiting or not self.queue:
            raise ValueError("No vote is open")
        i = self.queue[0]
        if not hidden(race, i) or race.clock != race.decisions*race.dt:
            raise DifferentPrefix("The sensor may already have read this height")
        ticket = changed(race.ticket, race.lanes[0], i, self.selected)
        alt = Race(ticket, rows=race.rows)
        try:
            alt.advance(race.clock)
            same_prefix(race, alt)
        except BaseException:
            alt.close()
            raise
        evidence = dict(bar=i+1, cm=self.selected, decision=race.decisions,
                        seconds=race.clock, gap_m=self.gap, kind=self.kind(),
                        before=[list(l.mask[i]) for l in race.lanes],
                        after=[list(l.mask[i]) for l in alt.lanes],
                        histories=[l.digest.hexdigest() for l in alt.lanes])
        self.history.append(evidence)
        self.message = f"Bar {i+1}    /    {self.kind()}    {self.selected} cm     ·     Same approach verified"
        self.time = race.clock
        self.waiting = False
        self.queue.pop(0)
        race.close()
        return alt

    def kind(self):
        return ("All lanes", "Middle lane", "Middle lane", "Middle reading")[self.start.lab]

    def key(self, key, race):
        if not self.waiting:
            return race
        if key == "space":
            try:
                return self.confirm(race)
            except DifferentPrefix:
                self.message = "Approach check failed. Original height kept."
                self.time = race.clock
                self.queue.pop(0)
                self.waiting = False
        elif key in ("left", "down", "right", "up"):
            delta = -1 if key in ("left", "down") else 1
            self.selected = min(55, max(5, self.selected + delta))
        else:
            for k, _, v in PRESETS:
                if k.lower() == key:
                    self.selected = v
        return race

    def record(self):
        return plain(dict(version=1, initial=asdict(self.start), votes=self.history))

    def note(self, t):
        if self.waiting:
            return "L   M   H    Choose     ↑ ↓    1 cm     Enter    Lock in     Esc    Return to start"
        if t - self.time < 1.3:
            return self.message
        if self.queue:
            return f"Audience vote     /     Bar {self.queue[0]+1} at 5.2 m to go      Space   Pause      T   Speed      ?   Help"
        return ""

    @staticmethod
    def click(x, y):
        if 232 <= y < 302:
            for i, key in enumerate(BUTTONS):
                if 861+i*240 <= x < 1081+i*240:
                    return key
        return None

    def paint(self, im):
        lab = self.start.lab
        i = self.queue[0]+1
        im[159:361,95:1825] = navy
        im[159:165,95:1825] = gold
        txt(im, f"AUDIENCE VOTE    /    BAR {i}", 145, 204, 30, gold, face="BlackItalic")
        txt(im, f"{self.gap:.2f} m left     ·     Height sensor opens at 3.6 m",
            1776, 204, 26, COLD, 1., "Heavy")
        txt(im, self.kind().upper(), 146, 268, 38, white, face="BlackItalic", width=426)
        txt(im, f"{self.selected} cm", 793, 265, 54, MINT, 1., "BlackItalic", 216)
        for j, (key, title, cm) in enumerate((*PRESETS, ("Enter", "Lock in", -1))):
            x = 861+j*240
            active = self.selected == cm
            slash(im, x, 232, 220, 70, MINT if j == 3 else gold if active else (115,66,33), 18)
            txt(im, key+"   "+title, x+109, 267, 27, navy if j == 3 or active else white,
                .5, "BlackItalic", 190)
        text = ("All three runners will face your choice. Will the last foot clear it?",
                "Only the middle hurdle changes. Each lane gets the correct reading.",
                "Only the middle hurdle changes. The outside lanes swap their readings.",
                "All three hurdles stay at 40 cm. Choose the number the middle runner sees.")[lab]
        txt(im, text, 145, 331, 26, white, face="Heavy", width=1600)


def verify_votes(saved, proof, rows=None):
    """Regenerate every vote as well as the ordinary course replay."""
    from extra_meet import Ticket
    if proof.get("version") != 1:
        raise ValueError("Unknown vote log")
    race = Race(Ticket(**proof["initial"]), rows=rows)
    try:
        vote = Vote(race.ticket)
        for item in proof["votes"]:
            vote.advance(race, race.ticket.seconds)
            if not vote.waiting or vote.queue[0] + 1 != item["bar"]:
                raise ValueError("Vote was outside the approach window")
            vote.selected = item["cm"]
            race = vote.confirm(race)
        vote.advance(race, race.ticket.seconds)
        if vote.waiting or not race.finished or vote.history != proof["votes"] or race.record() != saved:
            raise ValueError("Vote log or race differs from the regenerated history")
        return len(vote.history)
    finally:
        race.close()
