"""1920 × 1080 broadcast controls. Keyboard and pointer hit the same commands."""

from math import ceil
import lineup
import cv2 as cv
import numpy as np
from art27 import ink, mix, text, slash, white, gold, colors
from track import LIME, MUTED, BLUE, DARK, AQUA, BASES, label, plate
from show import HINTS
from meet import CUP, REFERENCE, LIVE_LENGTHS
from actors import NAMES
from rules import rank, centimetres, margin

TABS_TEXT = ("SHUFFLE", "CROWD CONTROL", "RELAY", "HURDLES", "STADIUM CUP", "SWIM", "BIPED")
TAB_W = (252, 338, 214, 252, 320, 226, 238)
CAMP = ("Earth practice", "Fixed worlds", "Switching worlds")
STAGE = ("UNTRAINED", "HALFWAY", "FINAL")
LIGHT = ink("d8eafa")
INK = ink("0b223e")
TINT = ink("244669")


def target(im, show, x, y, w, h, k, name, on=False, size=24, bg=BLUE, fg=white):
    show.targets.append((x, y, w, h, k))
    mx, my = show.hover
    col, ink_ = (LIME, DARK) if on else (bg, fg)
    if x <= mx < x + w and y <= my < y + h:
        col = mix(col, white, 0.15)
    slash(im, x, y, w, h, col, 10)
    label(im, name, x + w / 2, y + h / 2, size, ink_, 0.5)


def header(im, show):
    h = show.heat
    im[:91] = DARK
    for j, c in enumerate(colors):
        slash(im, 30 + j * 31, 21, 48, 48, c, 23)
    text(im, "THE IMPOSSIBLE OLYMPICS", 161, 45, 43)
    if show.reference:
        flag = "REPLAY" if show.phase != "end" else "VERIFIED REPLAY"
        if show.warning:
            flag = "REPLAY FAILED"
    elif h.cup:
        flag = "CUP  /  " + str(CUP.index(show.mode) + 1) + " OF 5"
    elif h.pilot:
        flag = "PPO PILOT"
    else:
        flag = "EXHIBITION"
    label(im, flag, 886, 45, 20 if len(flag) > 12 else 22, AQUA, 0.5)
    seed = f"#{h.plan.key}"
    if not h.cup and show.phase in ("ready", "end"):
        target(im, show, 1010, 19, 240, 52, "s", "S   " + seed, False, 25, INK, LIGHT)
    else:
        label(im, seed, 1130, 45, 26, LIGHT, 0.5)
    slow = "  ½×" if show.slow else ""
    clock = f"{h.seconds:05.2f}  /  {h.plan.seconds:.2f} s"
    label(im, clock, 1405, 45, 26 if h.plan.seconds == 100 else 29, white, 0.5)
    if show.slow:
        label(im, slow, 1565, 45, 22, gold, 0.5)
    target(im, show, 1605, 19, 132, 52, "h", "H  Help", size=22, bg=INK, fg=LIGHT)
    target(im, show, 1740, 19, 159, 52, "f", "F  Fullscreen", size=21, bg=INK, fg=LIGHT)
    im[89:94] = TINT
    im[89:94, : round(1920 * h.seconds / h.plan.seconds)] = LIME
    if show.phase in ("ready", "end"):
        im[94:164] = DARK
        x = 30
        for j, (item, w) in enumerate(zip(TABS_TEXT, TAB_W)):
            if j == 4 and h.cup:
                item = "CUP   " + str(CUP.index(show.mode) + 1) + " / 5   ›"
            target(im, show, x, 100, w - 3, 55, "tab" + str(j), item, show.tab == j, 23, INK, LIGHT)
            x += w
    else:
        slash(im, -45, 94, 650, 60, DARK, 30)
        tag = "REPLAY" if show.reference else "PAUSED" if show.phase == "paused" else "LIVE"
        label(im, tag, 32, 124, 25, LIME)
        text(im, show.mode.upper(), 178, 124, 32)
        if h.ghosts:
            target(
                im,
                show,
                1530,
                104,
                365,
                49,
                "g",
                "G    GHOSTS  " + ("ON" if show.show_ghosts else "OFF"),
                show.show_ghosts,
                22,
                DARK,
            )
        elif h.interactive:
            target(
                im,
                show,
                1465,
                104,
                432,
                49,
                "a",
                "A    FOLLOW SCRIPT" if show.call is not None else "SCRIPT ACTIVE",
                show.call is not None,
                22,
                DARK,
            )


def leg_commands(im, lane):
    """Two views of the six bounded commands sent to the purple walker's actuators."""
    # Track.draw has already updated the visualization's contact data at this pose.
    # Split insets keep both legs visible even when they coincide in the side view.
    pose = lane.pose()
    floor = lane.m.geom("floor").id
    touching = {i for c in lane.visual.contact if floor in c.geom and c.dist <= 0 for i in c.geom}
    for x, side, tint, start in ((25, "LEFT", AQUA, 3), (1413, "RIGHT", gold, 0)):
        slash(im, x, 166, 482, 155, DARK, 24)
        leg = pose[1+start:4+start]
        mid_pose = .5*(leg.min((0,1))+leg.max((0,1)))
        for a,b in (leg-mid_pose)*[103,-103] + [x+87,244]:
            plate(im, a, b, tint, 10)
        label(im, side + " LEG", x+157, 193, 23, tint)
        contact = lane.ids[3+start] in touching
        status = "AT FALL" if lane.fallen else "CONTACT" if contact else "AIR"
        label(im, status, x+434, 193, 19, tint if contact else LIGHT, 1)
        mid = x+336
        for j, name in enumerate(("HIP", "KNEE", "ANKLE")):
            y = 228 + 31*j
            label(im, name, x+157, y, 18, LIGHT)
            cv.rectangle(im, (mid-98, y-5), (mid+98, y+5), BLUE, -1)
            end = mid+round(98*lane.d.ctrl[start+j])
            cv.rectangle(im, (min(mid,end), y-5), (max(mid,end), y+5), tint, -1)
            cv.line(im, (mid, y-8), (mid, y+8), white, 2)


def overlay(im, show):
    h = show.heat
    mode = show.mode
    gait=mode=="Biped" and h.plan.seconds!=REFERENCE and lineup.has_walk()
    if show.phase == "ready":
        title = mode.upper()
        if mode == "Swimmer":
            title = "SWIM   /   " + ("ROOT POSITION" if h.plan.variant else "CENTER OF MASS")
        if mode == "Biped":
            title = "BIPED   /   UPRIGHT BONUS   " + ("1" if h.plan.variant else "3")
        if gait:
            title="BIPED   /   "+("LEARNING TO RUN" if h.plan.variant else "THE STRIDE TEST")
        if mode == "Legs":
            title = "ONE POLICY   /   TWO LEGS"
        if mode == "Partner":
            title = "LEFT LEG   /   " + ("LAST UPDATE" if h.plan.variant else "SELECTED")
        if show.reference:
            title = "REPLAY   /   " + title
        hint = HINTS["Cup" if h.cup else mode]
        if h.cup and h.plan.seconds != REFERENCE:
            hint = "Exhibition on the Stage 2.7 starts. Each duration has its own Cup and awards 3, 2 and 1 points."
        if mode == "Hurdles":
            hint = f"{len(h.plan.obstacles)} physical barriers. No obstacle sensors. Count the clean clears."
        if mode == "Relay":
            first, second = (t / 20 for t, _, _ in h.plan.relay)
            hint = f"Atlas and Jolt swap at {first:g} s and {second:g} s. Press J, K or L to take over."
        if mode == "Biped" and h.plan.seconds != REFERENCE:
            hint = "One training run. The third lane shows a checkpoint selected on ten development starts."
            if h.plan.finish_priority:
                hint = "Can it stay upright for 20 seconds? The third lane was selected for finishing consistently."
                if h.plan.seconds > 20:
                    hint = "Endurance test. The third lane was selected for reliable finishes at 20 seconds."
        if gait:
            hint=("Watch one policy learn across three checkpoints. A fall ends that lane." if h.plan.variant
                  else "Can the new walker beat both earlier policies and keep changing the lead foot?")
            if h.plan.seconds>20:
                hint="Trained for 20 s. Beyond that, every step is an endurance test."
        if mode == "Swimmer" and h.plan.variant:
            hint = "Watch the root move as the body curls. The gold cross tracks the center of mass."
        if show.reference:
            hint = (
                "This replay runs the saved inputs through the simulators again. Controls are locked."
            )
        slash(im, -65, 188, 1408, 136, DARK, 58)
        text(im, title, 47, 232, 53)
        label(im, hint, 48, 288, 25, LIGHT, face="Heavy")
        target(im, show, 1410, 202, 463, 105, "space", "START RACE   ›", True, 36)
    elif show.phase == "count":
        slash(im, 740, 174, 440, 166, DARK, 64)
        text(im, str(max(1, ceil(show.time_left))), 960, 255, 122, LIME, 0.5)
    elif show.phase == "end":
        if mode == "Partner":
            n = sum(not lane.fallen for lane in h.lanes)
            msg = f"{n} OF 3 UPRIGHT   /   {h.plan.seconds:g} s"
            hint = "Orange shares one policy. Cyan and purple trained only the left leg. V switches checkpoints."
        elif mode == "Legs":
            shared = h.lanes[2]
            msg = ("SHARED LEGS    /    " +
                   (f"FELL AT {shared.e.t*shared.e.dt:.2f} s" if shared.fallen
                    else f"FINISHED {h.plan.seconds:g} s UPRIGHT"))
            hint = ("The same leg controller at three training checkpoints." if h.plan.variant else
                    "Orange controls both legs together. Purple runs one copy of the same policy per leg.")
        elif gait:
            lane=h.lanes[2]
            msg="PURPLE   /   "+(f"FELL AT {lane.e.t*lane.e.dt:.2f} s" if lane.fallen
                                 else f"{lane.x:z.2f} m IN {h.plan.seconds:g} s")
            hint=f"{lane.leads.changes} supported lead changes. Count only a leading foot bearing weight on its own."
        elif h.pilot:
            msg = "TRAINING CHECKPOINTS"
            if mode == "Swimmer":
                hint = (
                    "Large number = root travel. Compare with center of mass (COM) below it."
                    if h.plan.variant
                    else "Forward travel of the whole body. Gold crosses show the centers of mass."
                )
            else:
                hint = "Each lane stops at the first fall. Distance is measured until that point."
        else:
            names = [name.upper() for name in NAMES]
            msg = margin(h.distances, names, True)
            if "WINS BY" in msg:
                a, b = sorted(h.distances, reverse=True)[:2]
                if a - b >= 1:
                    msg = msg.split(" WINS")[0] + f" WINS BY {a-b:.2f} m"
            hint = "Furthest at the horn, measured from the start. No cup points."
            if h.plan.obstacles:
                hint = (
                    "Ranked by distance. Clean clears exclude every barrier touched during the race."
                )
            if h.ghosts:
                hint = "Each lane’s gap is relative to the same start with its original controller."
            if h.cup:
                hint = "Cup total     " + "      /      ".join(
                    f"{n}  {p:g}" for n, p in zip(NAMES, show.total)
                )
                if len(show.points) == 5:
                    winners = [n.upper() for n, p in zip(NAMES, show.total) if p == max(show.total)]
                    msg = "CUP GOLD    " + " + ".join(winners)
        if h.cup and show.reference:
            hint = "Verified against the saved race. Replay adds no points."
        if show.warning:
            hint = show.warning
            if show.reference:
                msg = "REPLAY MISMATCH"
        slash(im, -90, 188, 1470, 134, DARK, 61)
        text(im, msg, 46, 233, 49, LIME)
        label(im, hint, 48, 285, 25, LIGHT, face="Heavy")
        target(im, show, 1408, 202, 460, 101, "r", "R    REPLAY", False, 33, DARK)
    else:
        stamp = h.last_swap
        if show.phase == "paused":
            msg = "PAUSED"
        elif h.all_down:
            msg = "ALL THREE DOWN"
        elif stamp is not None and h.seconds - stamp[0] < 1:
            msg = "CONTROLLERS SWAPPED"
        elif h.seconds < 0.55 and h.world == 0:
            msg = "GO!"
        elif mode == "Swimmer":
            msg = "SWIM   /   " + ("ROOT POSITION" if h.plan.variant else "CENTER OF MASS")
        elif gait:
            msg="BIPED   /   "+("TRAINING" if h.plan.variant else "THE STRIDE TEST")
        elif mode == "Biped":
            msg = "BIPED   /   UPRIGHT BONUS   " + ("1" if h.plan.variant else "3")
        elif mode == "Partner":
            msg = "LEFT TRAINED   /   RIGHT FIXED"
        elif mode == "Legs":
            msg = "ONE POLICY   /   TWO LEGS"
        else:
            msg = [
                "EARTH",
                f"MOON    {h.percent}% GRAVITY",
                f"BUTTER    {h.percent}% GRIP",
                f"SLEEPY    {h.percent}% REAR DRIVE",
            ][h.world]
        slash(im, 523, 172, 874, 76, DARK, 34)
        pulse = h.last_switch is not None and h.seconds - h.last_switch < 0.6
        text(im, msg, 960, 209, 43, gold if pulse else white, 0.5)
        if h.all_down:
            phrase = "All distances locked   /   D for results"
        elif mode == "Partner":
            phrase = "Purple walker   /   deterministic commands"
        elif mode == "Legs":
            phrase = "Purple walker   /   motor commands from −1 to +1"
        elif gait:
            phrase="Lead changes require a 10 cm lead and one weight-bearing foot"
        elif h.pilot:
            phrase = (
                "Gold cross   /   center of mass (COM)" if mode == "Swimmer" else "A fall ends that lane"
            )
        elif h.ghosts:
            phrase = (
                "Pale runners keep the original controllers"
                if show.show_ghosts
                else "Lane colors show the active controllers"
            )
        elif show.phase == "paused":
            phrase = "Press . for a single decision"
        elif h.plan.obstacles:
            phrase = "Barriers are physical   /   no obstacle sensors"
        else:
            v = [100, 100, 100]
            if h.world:
                v[h.world - 1] = h.percent
            phrase = f"Gravity  {v[0]}%      /      Grip  {v[1]}%      /      Rear drive  {v[2]}%"
        slash(im, 595, 250, 730, 50, INK, 23)
        label(im, phrase, 960, 275, 25, LIGHT, 0.5)
        if mode in ("Legs", "Partner"):
            leg_commands(im, h.lanes[2])
        if pulse:
            im[389:395] = gold


def lanes(im, show):
    h = show.heat
    places = rank(centimetres(h.distances))
    for i, base in enumerate(BASES):
        y = base - 144
        lane = h.lanes[i]
        who = h.drivers[i]
        color = colors[who]
        slash(im, -65, y, 390, 142, DARK, 39)
        slash(im, -40, y, 69, 142, color, 27)
        name = STAGE[i] if h.pilot else NAMES[i].upper()
        if show.mode == "Biped" and h.plan.seconds != REFERENCE:
            name = ("UNTRAINED", "EARLIER", "SELECTED")[i]
            if lane.show_gait:
                name=(("START","EARLY","SELECTED") if h.plan.variant else ("UPRIGHT","EARLY GAIT","NEW GAIT"))[i]
        if show.mode == "Legs":
            name = ("UNTRAINED" if h.plan.variant else "WHOLE BODY", "EARLY LEGS", "SHARED LEGS")[i]
        if show.mode == "Partner":
            name = ("SHARED LEGS", "1× NOISE", "2× NOISE")[i]
        face = colors[i] if h.ghosts else color
        text(im, name, 42, y + 30, 27 if show.mode in ("Legs", "Partner") else 30, face)
        if not h.pilot and show.phase in ("live", "end", "paused"):
            label(im, "#" + str(places[i]), 275, y + 30, 25, gold, 1)
        if show.phase == "ready" and not h.pilot:
            txt = CAMP[i]
            if h.ghosts:
                txt = "Controller swap"
            label(im, txt, 43, y + 77, 24, white, face="Heavy")
        else:
            label(im, f"{centimetres([lane.x])[0]+0.:.2f} m", 42, y + 76, 36, white)
        if h.pilot:
            msg = f"{lane.steps:,} steps"
            if show.mode=="Biped" and lane.show_gait and show.phase!="ready":
                msg=f"{lane.leads.changes} lead changes"
            if show.mode == "Partner" and i:
                msg = f"+{lane.steps:,} steps"
            if lane.fallen:
                msg = f"Fall at {lane.e.t*lane.e.dt:.2f} s"
            if show.mode == "Swimmer" and h.plan.variant and show.phase != "ready":
                msg = f"COM   {lane.e.com:+z.2f} m"
        elif h.ghosts:
            if show.phase == "end":
                msg = f"vs ghost  {lane.x-h.ghosts[i].x:+z.2f} m"
            else:
                msg = "Control   " + NAMES[who]
        elif h.plan.obstacles:
            msg = f"{lane.clear} clean   /   {len(lane.hits)} hit"
        elif h.cup and show.phase == "end":
            pts = h.result()["points"][i]
            msg = "Replay" if show.reference else f"{pts:g} cup point" + ("" if pts == 1 else "s")
        elif show.phase == "ready":
            msg = "Lane 0" + str(i + 1)
        else:
            msg = f"{lane.d.qvel[0]:z.1f} m/s"
        label(im, msg, 42, y + 117, 22, color if h.ghosts else MUTED, face="Heavy")


def dock(im, show):
    h = show.heat
    if show.phase in ("ready", "end"):
        first = (
            "SPACE    START"
            if show.phase == "ready"
            else ("SPACE    NEXT HEAT" if h.cup else "SPACE    NEW RACE")
        )
        target(im, show, 26, 998, 377, 60, "space", first, True, 24)
        second = "N    NEXT HEAT" if h.cup else "N    NEW SEED"
        target(
            im,
            show,
            414,
            998,
            310,
            60,
            "n" if show.phase == "ready" else "r",
            second if show.phase == "ready" else "R    REPLAY",
            False,
            24,
        )
        if show.mode == "Partner":
            target(im, show, 739, 998, 228, 60, "v",
                   "V   SELECTED" if h.plan.variant else "V   LAST", False, 21)
            target(im, show, 978, 998, 245, 60, "p", "P   BIPED", False, 22)
            info = ""
        elif show.mode in ("Legs", "Biped") and show.seconds != REFERENCE:
            paired = show.mode == "Legs"
            if paired:
                v_label = "COMPARE" if h.plan.variant else "TRAINING"
            else:
                v_label = "BONUS 3" if h.plan.variant else "BONUS 1"
                if lineup.has_walk():
                    v_label="COMPARE" if h.plan.variant else "TRAINING"
            target(im, show, 739, 998, 209, 60, "v", "V   " + v_label, False, 21)
            target(im, show, 956, 998, 267, 60, "l",
                   "L   BIPED" if paired else "L   SHARED LEGS", paired, 22)
            target(im, show, 1410, 322, 463, 60, "p", "P    ONE LEG FIXED", False, 22)
            info = ""
        elif h.pilot:
            alternative = "REVISED PILOT" if h.plan.variant else "ORIGINAL PILOT"
            if h.plan.seconds != REFERENCE:
                alternative = "CENTER OF MASS" if h.plan.variant else "ROOT POSITION"
            target(
                im,
                show,
                748,
                998,
                454,
                60,
                "v",
                "V    " + alternative,
                False,
                24,
            )
            info = "One training run    /    three checkpoints"
        elif h.cup:
            info = "Fixed development scripts    /    3, 2, 1 points    /    ties share points"
        elif h.ghosts:
            info = "J    Lanes 1–2         K    Lanes 2–3         L    Lanes 1–3         G    Ghosts"
        else:
            info = (
                "1    Moon        2    Butter        3    Sleepy        0    Earth        A    Auto"
            )
        if h.plan.seconds == REFERENCE:
            label(im, info, 1857, 1029, 25, LIGHT, 1, face="Heavy")
        else:
            if not h.pilot:
                label(im, "20 s training", 974, 1029, 24, AQUA, 0.5)
            label(im, "RACE", 1272, 1029, 22, LIGHT, 0.5)
            for j, seconds in enumerate(LIVE_LENGTHS):
                target(im, show, 1320 + 115*j, 998, 111, 60, f"length-{seconds}",
                       f"{seconds} s", h.plan.seconds == seconds, 24)
        return
    action = {"count": "SKIP", "paused": "RESUME", "live": "PAUSE"}[show.phase]
    target(im, show, 24, 995, 275, 66, "space", "SPACE   " + action, True, 23)
    if h.interactive:
        for j, name in enumerate(("EARTH", "MOON", "BUTTER", "SLEEPY")):
            active = (show.call if show.call is not None else h.world) == j
            target(im, show, 309 + 205 * j, 995, 201, 66, str(j), f"{j}   {name}", active, 23)
        if h.ghosts:
            for j, (key, pair) in enumerate((("J", "1–2"), ("K", "2–3"), ("L", "1–3"))):
                target(
                    im,
                    show,
                    1142 + 195 * j,
                    995,
                    191,
                    66,
                    key.lower(),
                    f"{key}   {pair}",
                    False,
                    24,
                    TINT,
                )
            target(im, show, 1728, 995, 166, 66, "a", "A  PHYS AUTO", show.call is not None, 18)
        else:
            target(im, show, 1150, 995, 94, 66, "-", "−", False, 36)
            w = h.world if show.call is None else show.call
            p = (h.percent if show.call is None else show.pct[w - 1]) if w else 100
            label(im, f"{p}%", 1330, 1028, 29, white, 0.5)
            target(im, show, 1412, 995, 94, 66, "=", "+", False, 36)
            target(im, show, 1530, 995, 360, 66, "t", "T   HALF SPEED", show.slow, 23)
    else:
        target(im, show, 322, 995, 340, 66, "t", "T   HALF SPEED", show.slow, 23)
        if h.all_down:
            target(im, show, 688, 995, 390, 66, "d", "D    SHOW RESULTS", True, 23)
        label(
            im,
            "Inputs locked    /    H    Help          Esc    Back to start",
            1856,
            1028,
            26,
            LIGHT,
            1,
        )


def draw(show):
    im = np.empty((1080, 1920, 3), np.uint8)
    show.targets.clear()
    show.track.draw(im, show.heat, show.show_ghosts)
    lanes(im, show)
    header(im, show)
    overlay(im, show)
    dock(im, show)
    if show.help or show.enter is not None:
        show.targets.clear()
        im[:] = cv.convertScaleAbs(im, alpha=0.34)
        if show.enter is not None:
            slash(im, 381, 304, 1160, 456, DARK, 50)
            text(im, "RACE NUMBER", 960, 388, 46, LIME, 0.5)
            label(im, (show.enter or "0–99999999") + "_", 960, 500, 57, white, 0.5)
            label(
                im,
                "Type up to eight digits. Enter loads the race. Esc cancels.",
                960,
                599,
                30,
                MUTED,
                0.5,
            )
            target(im, show, 762, 650, 396, 66, "space", "LOAD SEED", True, 26)
        else:
            slash(im, 180, 69, 1560, 948, DARK, 96)
            text(im, "RACE CONTROLS", 332, 157, 56, LIME)
            target(im, show, 1319, 118, 286, 69, "h", "H    CLOSE", True, 26)
            rows = [
                (
                    "Space",
                    "Start, skip the countdown, pause or resume. At the horn, set up the next heat.",
                ),
                (
                    "Left / Right   ·   N   ·   S",
                    "Choose an event, draw a new race number or type your own before the start.",
                ),
                (
                    "1   2   3   0",
                    "Moon, Butter, Sleepy or Earth for all lanes. The latest choice stays active.",
                ),
                (
                    "−   +   ·   A",
                    "Adjust the active percentage in steps of five. A restores the event script.",
                ),
                (
                    "J   K   L",
                    "Swap lanes 1–2, 2–3 or 1–3. The first manual swap cancels later automatic swaps.",
                ),
                (
                    "G",
                    "Show or hide the relay ghosts. Each keeps its original controller under the same physics.",
                ),
                (
                    "T   ·   Period",
                    "Toggle half speed. While paused, advance one decision interval with the period key.",
                ),
                (
                    "R",
                    "After the horn, rerun the recorded race with the same commands. Replays earn no points.",
                ),
                (
                    "F   ·   Esc   ·   Q",
                    "Toggle fullscreen, return to the start or quit. Esc at the start also exits.",
                ),
            ]
            if show.mode in ("Biped", "Legs") and show.seconds != REFERENCE:
                rows[2:6] = [
                    ("L", "Switch between Biped and Shared Legs before the race or after the horn."),
                    ("V", "In Shared Legs, change lane 1 between the whole-body walker and an untrained leg policy."
                     if show.mode == "Legs" else ("Compare policies or view the learning progress of the new walker." if lineup.has_walk() else "Switch the upright bonus between 1 and 3 before the race or after the horn.")),
                    ("Lane 3", "Aqua and gold show left and right motor commands. Both legs use the same policy."
                     if show.mode == "Legs" else ("Purple was selected for distance, alternating supports and finishing 20 s upright." if lineup.has_walk() else "The third checkpoint was selected for finishing 20 seconds upright.")),
                    ("Finish", "A fall stops that lane. If all three fall, press D to see the results immediately."),
                ]
            if show.mode == "Partner":
                rows[2:6] = [
                    ("P", "Return to Biped before the start or after the horn."),
                    ("V", "Compare the selected checkpoints with the last update of each training run."),
                    ("Training", "Orange uses one policy twice. Only the left controller learned in lanes 2 and 3."),
                    ("Exploration", "Purple began training with twice the noise scale of cyan. Racing uses mean actions."),
                ]
            for j, (key, hint) in enumerate(rows):
                y = 254 + 74 * j
                cv.line(im, (329, y - 36), (1590, y - 36), BLUE, 1)
                label(im, key, 332, y, 25, AQUA)
                label(im, hint, 654, y, 22, white, face="Heavy")
            label(
                im,
                ("[   ]    Change race length before the start. Each length has its own Cup."
                 if show.seconds != REFERENCE else
                 "Cup and pilot controls are locked. Only the five Stadium Cup heats award points."),
                960,
                948,
                26,
                gold,
                0.5,
            )
    return im
