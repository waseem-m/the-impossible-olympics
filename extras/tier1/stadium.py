"""Broadcast the live solver states with the existing painted stadium and team kit."""
import cv2 as cv
import numpy as np

from art27 import AA, ink, gold, white, navy, colors
from track import BASES, race_camera, layers
from lens_extra import typefit as title, MINT, RED, COLD, draw_bar
from arena_runtime.surface import scene, digits
from arena_runtime.graphics import draw_body, logo, pill, fill, border, INK, STEEL, QUIET, LIGHT


RACES = {"schools": "Running schools", "timing": "The timing trap",
         "jump": "Living hurdles", "change": "The obstacle test",
         "teacher": "The comeback", "copy": "Copy the champion"}
ASK = {
    "schools": "Which practice will work when the ground changes?",
    "timing": "Can practice against a rival beat random surprises?",
    "jump": "Which practice will carry over to this course?",
    "change": "Can extra training beat the original athlete?",
    "teacher": "Can a runner recover a jump it once knew?",
    "copy": "Does the student need a reward to recover?",
}
NAMES = dict(T1="Earth", T5="Static laws", T6="Switches", T8="Rival timing",
             random="Random timing", ordinary="Ordinary", randomized="Random order",
             adversarial="Rival order", early="Early", late="Late",
             kl="PPO + teacher", copy="Copy", ppo="More PPO")
EXPLAIN = dict(T1="Earth in every race", T5="One law per race",
               T6="The law changes mid-race", T8="Trained against a frozen rival",
               random="Random onset in practice", ordinary="Standard course in practice",
               randomized="Six orders, chosen at random", adversarial="A rival chose the order",
               early="Restore the old policy", late="Before the rescue",
               kl="Train with advice from Early", copy="Imitate the older policy",
               ppo="Continue training from Late")
EVENT_LABEL = dict(earth="Earth", moon="Moon all race", ice="Ice all race", leg="Weak leg all race",
                   to_moon="Moon Bounce", to_ice="Butter Track", to_leg="Sleepy Leg",
                   moon_ice="Moon then ice", ice_moon="Ice then Moon", ordinary="Familiar course",
                   height="New heights", spacing="New spacing", both="New heights and spacing",
                   opponent="Opponent chooses each lane", attack_to_moon="Rival times the Moon",
                   attack_to_ice="Rival times the ice", attack_to_leg="Rival times the fault")
LAW = ("Earth", "Moon", "Ice", "Weak leg")
STEPS = ("Normal conditions", "25% gravity", "5% friction", "35% leg drive")
FRESH = ink("14b8a6")
HUSH = ink("081b36")
COOL = ink("b8cfe2")


def name(t, role):
    if role == "parent":
        return ("Parent T6" if t.running else ("Vault" if t.body == "cat" else "Spring"))
    return NAMES[role]


def event(t):
    return EVENT_LABEL.get(t.event, "Order "+t.event)


def subtitle(t):
    return "Cat" if t.body == "cat" else "Biped"


def settings(t):
    if t.running:
        return "20 seconds    /    Farthest wins"
    return ("80 metres    /    7 bars" if t.body == "cat" else "24 metres    /    3 bars")


def backdrop(k=0):
    im = np.full((1080, 1920, 3), navy, np.uint8)
    scene(im, k, -8., 48., 0., False)
    return im


def sky(t, layer):
    return 4 if layer == 2 and t.event in ("moon_ice", "ice_moon") else layer


def chip(im, text, x, y, size, bg, fg, width):
    pill(im, text, x, y, width, round(size*1.95), bg, fg, size)


def lower(im, text, subject, accent=MINT):
    fill(im, 0, 978, 1920, 102, navy)
    title(im, subject, 39, 1029, 30, accent, face="BlackItalic", width=344)
    fill(im, 406, 1005, 3, 48, STEEL)
    title(im, text, 451, 1029, 31, white, face="Heavy", width=1425)


def strip(im, t, status, ms=0, clock=True):
    fill(im, 0, 0, 1920, 119, navy)
    logo(im, RACES[t.game].upper(), "THE IMPOSSIBLE OLYMPICS", 658, 113)
    title(im, f"{subtitle(t).upper()}     /     "+("ALL STARTS" if status == "STUDY" else "EXHIBITION"), 718, 34, 22, COOL)
    caption = ("Five changing races" if t.running else "Familiar course") if status == "STUDY" else event(t)
    title(im, caption, 716, 78, 32, white, face="BlackItalic", width=508)
    chip(im, status, 1264, 30, 26, RED if status == "LIVE" else gold, INK, 278)
    if clock:
        digits(im, f"{ms/1000:.2f} s", 1880, 54, 54, white, navy, 1.)
    else:
        title(im, "96 starts" if status == "STUDY" else str(t.key), 1880, 56, 31, white, 1.)
    fill(im, 0, 112, 1920, 7, STEEL)
    if clock:
        fill(im, 0, 112, round(1920*ms/t.end), 7, gold)


def info(im, t, ms, worlds, state):
    if t.running:
        law = worlds[0]
        if t.attack:
            line = "Each athlete faces its own clock"
        else:
            detail = STEPS[law]
            if law == 3:
                detail = "35% "+("rear" if t.body == "cat" else "left")+" drive"
            line = LAW[law]+"    /    "+detail
    else:
        line = "First legal finish wins"
    chip(im, line, 41, 156, 32, navy, MINT if t.running and law else white, 680)
    if state:
        chip(im, state, 1220, 156, 29, navy, gold, 656)


def strip_label(im, lane, i, ms, vote):
    base, tint = BASES[i], colors[i]
    role = name(lane.ticket, lane.file.name)
    y = base-150
    fill(im, 18, y, 254, 126, navy)
    fill(im, 18, y, 7, 126, tint)
    title(im, f"{i+1}   {role}", 36, y+25, 25, tint, face="BlackItalic", width=221)
    done = lane.finished(ms)
    if done and not lane.ticket.running:
        q = lane.summary
        mark = f'{q["time"]:.3f} s' if q["legal"] else f'{q["prefix"]} clear'
        digits(im, mark, 36, y+65, 30, white)
        note = "Qualified" if q["legal"] else {"contact": "Bar hit", "hit": "Bar hit",
               "invalid": "Invalid jump", "timeout": "Out of time", "fall": "Fall"}.get(q["reason"], "DQ")
        title(im, note, 36, y+102, 22, MINT if q["legal"] else RED)
    else:
        digits(im, f"{lane.pos(ms):.2f} m", 36, y+65, 29)
        if done:
            alive = lane.summary["survive"]
            title(im, "At the bell" if alive else "Fall", 36, y+102, 23, MINT if alive else RED)
        elif not lane.ticket.running and lane.hits(ms):
            title(im, "Contact", 36, y+102, 22, RED)
        else:
            digits(im, f"{lane.velocity(ms):z.1f} m/s", 36, y+102, 21, COLD)
    if vote == i:
        title(im, "PICK", 255, y+102, 17, gold, 1.)


def markers(im, lane, ms, left, base, scale, x, detail=False, tags=True):
    if lane.ticket.running:
        return
    hits = lane.hits(ms)
    for j, (pos, cm) in enumerate(lane.bars(ms)):
        at = round((pos-left)*scale)
        if not -10 <= at <= im.shape[1]+10:
            continue
        hit = j in hits
        draw_bar(im, at, base, cm/100, scale, "hit" if hit else None)
        if detail:
            if 38 < at < im.shape[1]-43 and abs(x-at) > 155:
                title(im, str(cm)+" cm", at, base-97, 20, gold, .5)
        elif tags and 325 < at < 1875 and abs(x-at) > 94 and scale >= 13:
            pill(im, "HIT" if hit else str(cm), at-32, base-119, 64, 35,
                 RED if hit else navy, INK if hit else gold, 21)
    finish = 80 if lane.cat else 24
    u = round((finish-left)*scale)
    if not detail and 284 <= u < 1920:
        for j in range(14):
            y = base-155+12*j
            fill(im, u-6, y, 6, 12, navy if j%2 else white)
            fill(im, u, y, 6, 12, white if j%2 else navy)


def detail_view(im, lane, ms, pose, i):
    frame = im[141:375, 36:1884]
    frame[:] = HUSH
    c = colors[i]
    base, centre, r = 199, 882, lane.pos(ms)
    scale = min(138., 179./max(.5, pose[:, :, 1].max()+.16))
    frame[base:] = LIGHT
    cv.line(frame, (0, base), (1848, base), white, 3, AA)
    for n in range(int(r)-11, int(r)+16):
        at = round(centre+(n-r)*scale)
        cv.line(frame, (at, base+5), (at, base+21), QUIET, 2, AA)
    markers(frame, lane, ms, r-centre/scale, base, scale, centre, True)
    weak = lane.ticket.running and lane.world(ms) == 3
    draw_body(frame, "cat" if lane.cat else "walk", pose, r, 0.,
              centre, base, scale, c, ms/1000, weak)
    fill(frame, 0, 0, 390, base-6, HUSH)
    title(frame, f"LANE {i+1}     /     DETAIL", 28, 40, 24, COOL)
    title(frame, name(lane.ticket, lane.file.name), 26, 104, 43, c, face="BlackItalic", width=337)
    if lane.ticket.running:
        metric = STEPS[lane.world(ms)]
    else:
        ahead = [(x-r, h) for x, h in lane.bars(ms) if x >= r-1.]
        metric = f"Bar {ahead[0][1]} cm" if ahead else ("Order pending" if not lane.bars(ms) else "Runout")
    chip(frame, metric, 1467, 34, 25, LIGHT, white, 336)
    border(im, 36, 141, 1848, 234, c, 3)


class Director:
    """Sample the causal 40 m camera at 50 Hz. Seeking never reads a future pose."""
    def __init__(self, race):
        self.race = race
        self.camera = []

    def view(self, ms):
        lanes = self.race.lanes
        while len(self.camera) <= ms//20:
            t = len(self.camera)*20
            centres = [a.pos(t) for a in lanes]
            height = max(a.q[a.at(t), 1] for a in lanes)
            cap = 141/max(height+1.02, 1.)
            old = self.camera[-1] if self.camera else (None, None)
            self.camera.append(race_camera(min(centres), max(centres), cap, .02, *old))
        cam, scale = self.camera[ms//20]
        return cam-1100/scale, scale

    def frame(self, ms, status="LIVE", vote=None, focus=None, caption=None, tags=True):
        race = self.race
        assert 0 <= ms <= race.ms
        t = race.ticket
        left, scale = self.view(ms)
        im = np.empty((1080, 1920, 3), np.uint8)
        worlds = [a.world(ms) if t.running else 0 for a in race.lanes]
        # A stopped Biped keeps its final score. Base the broadcast environmental
        # cue on an active lane, even when the first lane fell before a manual change.
        leading = next((i for i, e in enumerate(race.lanes) if not e.finished(ms)), 0)
        if t.running and not t.attack:
            worlds = [worlds[leading]] * len(race.lanes)
        layer = worlds[0] if len(set(worlds)) == 1 else 0
        scene(im, sky(t, layer), left, scale, ms/1000, False)
        strip(im, t, status, ms)
        flag = ""
        if t.running:
            for at, applied in race.lanes[leading].override:
                if at <= ms:
                    flag = "Audience choice" if applied is not None else ""
            if not flag:
                flag = settings(t)
        elif t.attack:
            flag = "A rival sets each lane"
        else:
            flag = settings(t)
        info(im, t, ms, worlds, flag)
        start = round(-left*scale)
        if 304 < start < 365:
            pill(im, "START", start-55, 944, 110, 32, navy, gold, 19)
        for i, a in enumerate(race.lanes):
            base, c, x = BASES[i], colors[i], (a.pos(ms)-left)*scale
            pose = a.pose(ms)
            markers(im, a, ms, left, base, scale, x, tags=tags)
            draw_body(im, "cat" if a.cat else "walk", pose, a.pos(ms), 0.,
                      x, base, scale, c, ms/1000, worlds[i] == 3)
            strip_label(im, a, i, ms, vote)
            if t.running and t.attack:
                if not a.finished(ms):
                    chip(im, LAW[worlds[i]], 289, base-158, 20, navy, c, 139)
            if focus == i:
                detail_view(im, a, ms, pose, i)
        if caption:
            lower(im, *caption)
        elif not t.running:
            lower(im, "Height in cm       1–3   Detail        Space   Pause        S   Slow        Q   Menu",
                  "Hurdles", gold)
        elif t.attack:
            lower(im, "1–3   Detail        Space   Pause        S   Slow        Q   Menu", "Individual attacks")
        else:
            lower(im, "E   Earth      M   Moon      I   Ice      L   Weak leg      0   Schedule      1–3   Detail      Space   Pause      Q   Menu",
                  "Change the law")
        return im

    def score(self, vote=None, caption=None):
        race = self.race
        t = race.ticket
        winners = race.result()
        im = self.frame(race.end, "RESULT", vote)
        tint = colors[winners[0]] if len(winners) == 1 else gold
        if len(winners) == 1:
            who = name(t, race.lanes[winners[0]].file.name)
            outcome = who+" wins"
        elif winners:
            outcome = "Shared first place"
        else:
            outcome = "No legal finish"
        fill(im, 46, 149, 1828, 211, HUSH)
        fill(im, 46, 149, 10, 211, tint)
        title(im, outcome, 89, 213, 58, tint, face="BlackItalic", width=1020)
        rule = "Distance after 20 seconds" if t.running else "Only a legal time can win"
        if vote is not None:
            rule += "     /     "+("Your pick won" if vote in winners else "Your pick did not win")
        title(im, rule, 90, 296, 31, white, width=1078)
        title(im, "EXHIBITION START", 1804, 208, 26, COOL, 1.)
        title(im, str(t.key), 1806, 281, 43, white, 1.)
        for i in winners:
            border(im, 17, BASES[i]-152, 256, 129, gold, 3)
        lower(im, *(caption or ("Space   Same race       R   Replay       N   New start       Q   Choose event",
                                "Results", tint)))
        return im
