from art import *
from optics import dolly
from settings import PERCENT, EVENTS, GROWTH
from rules import award, order, rank, centimetres, replay_order, margin, gap_text, recovery_text
import json
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from pathlib import Path

info = json.load(open("cache/verified.json"))
names = ["BLITZ", "ATLAS", "JOLT"]
titles = [e.upper() for e in EVENTS]
conditions = [
    "EARTH",
    f"GRAVITY   {PERCENT[1]}%",
    f"GRIP   {PERCENT[2]}%",
    f"REAR DRIVE   {PERCENT[3]}%",
    f"GRIP   {PERCENT[2]}%",
]


def badge(im):
    text(im, "FILMED HEAT", 783, 77, 19, white, 1, "Heavy")


def camera(x, limit):
    # Track a smoothed group, anticipating separation to avoid pumping within strides.
    mid = gaussian_filter1d((x.max(0) + x.min(0)) * 0.5, 21, mode="nearest")
    radius = maximum_filter1d(abs(x - mid).max(0), 101, mode="nearest")
    s = gaussian_filter1d(690 / np.maximum(radius, 690 / limit), 26, mode="nearest")
    ahead = gaussian_filter1d(np.maximum(0, 340 - radius * s * 0.51), 16)
    return mid + ahead / s, s


class Heat:
    def __init__(self, key, chapter=0, replay=False):
        self.key = key
        self.replay = replay
        self.growth = key == "growth"
        self.ghost = key == "ghost"
        self.swap = key.startswith("swap")
        self.race = key.isdigit()
        self.chapter = chapter
        self.donor = int(key[-1]) if self.swap else None
        self.data = dict(np.load("cache/" + key + ".npz"))
        self.record = dict(info[key])
        if self.ghost:
            # Identify the runner and control from the verified paths, regardless of finish order.
            self.subject, rows = ghost_layout(self.data["x"], self.data["tape"])
            for field in ("pose", "x", "hits"):
                self.data[field] = self.data[field][rows]
        if self.race:
            self.record["points"] = np.array(info[key]["points"])
        self.dist = self.data["x"]
        self.velocity = rolling_speed(self.dist)
        if self.race:
            self.air = airtime(self.data["contact"])
        self.a, self.b = [self.record[q] * 5 for q in ["a", "b"]]
        self.actors = (
            [chapter]
            if self.growth
            else (sorted(replay_order(self.dist[:, -1])) if replay else list(range(len(self.dist))))
        )
        self.cam, self.scale = camera(
            self.data["x"][self.actors],
            225 if replay else (240 if self.growth else (100 if self.swap else 128)),
        )
        self.cam -= (90 if self.swap else 48) / self.scale
        if self.race and not replay:
            self.cam, self.scale = dolly(self.dist)
        self.title = (
            titles[int(key)]
            if self.race
            else (
                "LEARNING TO RUN"
                if self.growth
                else "THE GHOST RACE" if self.ghost else "CONTROLLER SWAP"
            )
        )
        self.worlds = self.data["tape"].repeat(5)
        if key in ("4","5"):
            self.worlds[self.worlds == 2] = 4
        self.changes = np.where(np.diff(self.worlds) != 0)[0] + 1
        self.dist = self.data["x"]

    def frame(self, t, start=0, end=0):
        im = np.empty((H, W, 3), np.uint8)
        k = self.worlds[min(t, 1279)]
        s, cam = self.scale[t], self.cam[t]
        bases = background(im, k, cam, s, t, len(self.actors), self.swap or self.ghost)
        ranks = rank(centimetres(self.dist[:, t]))
        for j, i in enumerate(self.actors):
            base = bases[j]
            world = k
            ghost = self.ghost and i == 0
            if self.swap:
                if i < 2:
                    world = 0
                actor = (1 + i % 2) if t >= self.a else self.donor
                tag = ("DRY" if i < 2 else "TEST") + "   " + names[actor]
            elif self.ghost:
                actor = self.subject
                tag = "GHOST" if ghost else names[actor]
                if ghost:
                    world = 0
            elif self.growth:
                actor = 0
                tag = "BLITZ"
            else:
                actor = i
                tag = names[actor]
            c = white if ghost else colors[actor]
            if self.race and not self.replay and k:
                traces(im, self.data, i, t, base, cam, s, k, c)
            x, p = runner(im, self.data, i, t, base, cam, s, c, world, ghost)
            if self.replay:
                cv.line(im, (round(x), base + 2), (round(x), base + 24), navy, 6, AA)
                cv.line(im, (round(x), base + 2), (round(x), base + 24), c, 3, AA)
            dist = self.dist[i, t]
            w = 268 if self.swap else 224
            # Track the body origin rather than the oscillating head.
            left = (
                round(x - 0.89 * s - w + 16)
                if not self.race or self.replay
                else round(x - w - 0.70 * s)
            )
            y = base - (94 if self.swap else 138 if self.race and not self.replay else 174)
            # Labels sit clear of the capsule even when a runner is at the back of a wide field.
            if left<12 and x<244:
                left=round(x + 1.08*s+16)
            left = max(12, min(W-w-12,left))
            slash(im, left, y, w, 41)
            poly(im, [(left + w - 42, y + 40), (left + w - 14, y + 40), (left + w - 21, y + 56)], navy)
            if self.race:
                text(im, str(ranks[i]) if t > 0 else "•", left + 25, y + 20, 21, gold, 0.5)
            text(im, tag, left + (42 if self.race else 18), y + 20, 24 if self.swap else 26, c)
            text(
                im,
                f"{centimetres(dist):z.2f} m" if end or self.replay else f"{dist:z.1f} m",
                left + w - 17,
                y + 21,
                19,
                white,
                1,
                "Heavy",
            )
            if self.race and not self.replay and t > 0 and not end:
                speed = f"{self.velocity[i,t]:z.1f} m/s"
                if k == 1 and hasattr(self, "air") and self.air[i, t] >= 12:
                    speed = f"AIR   {self.air[i,t]/100:.2f} s"
                slash(im, left + 8, y + 41, 133, 27, navy, 9)
                text(
                    im,
                    speed,
                    left + 74,
                    y + 54,
                    18,
                    gold if speed.startswith("AIR") else white,
                    0.5,
                    "Heavy",
                )
        self.overlay(im, t, k, start, end)
        return im

    def overlay(self, im, t, k, start, end):
        # Fixed identity and time, clearing the concept's embedded top marks.
        slash(im, -90, 0, 951, 110, navy, 61)
        for j, c in enumerate(colors):
            slash(im, 33 + 33 * j, 20, 52, 57, c, 29)
        text(im, "THE IMPOSSIBLE OLYMPICS", 169, 35, 42)
        text(im, self.title, 169, 76, 32, gold)
        badge(im)
        slash(im, 1500, 0, 470, 70, navy, 32)
        text(im, "REPLAY   ½×" if self.replay else "RACE TIME", 1557, 34, 21, gold)
        text(im, f"{t//100:02d}.{t%100:02d} s", 1888, 34, 35, white, 1, "Black")
        changed = self.changes[self.changes <= t]
        elapsed = t - changed[-1] if len(changed) else 1000
        headline = conditions[k] if k else ("EARTH RESTORED" if len(changed) else "EARTH")
        sub = ""
        if self.replay:

            headline = margin(self.dist[self.actors, t], [names[i] for i in self.actors])
            sub = "LEADERS ONLY    /    CENTRE MARKS"
        elif self.growth:
            n = self.record["epochs"][self.chapter]
            headline = "UNTRAINED" if not n else f"{n*1536:,} TRAINING STEPS"
            sub = f"CHECKPOINT  {self.chapter+1} / 4     /     SAME START"
        elif self.ghost:
            headline = gap_text(self.dist[0, t] - self.dist[1, t], names[self.subject])
            sub = (
                "GHOST STAYS ON DRY GROUND"
                if t < self.a
                else names[self.subject]
                + "   /   "
                + (f"{PERCENT[2]}% GRIP" if k else "GRIP RESTORED")
            )
        elif self.swap:
            headline = (
                names[self.donor] + "   /   ONE STARTING BODY"
                if t < self.a
                else (names[self.donor] + " BODY  /  TWO BRAINS" if k else "EARTH RESTORED")
            )
            sub = (
                "FOUR IDENTICAL COPIES"
                if t < self.a
                else ("DRY STAYS ON EARTH    •    TEST GETS ICE" if k else "BOTH SURFACES DRY")
            )
        elif self.key == "0":
            headline = "EARTH   /   12.80 s DASH"
        if elapsed < 36:
            a = 0.43 * (1 - elapsed / 36) ** 3
            cv.addWeighted(im, 1 - a, np.full_like(im, 255), a, 0, im)
        if start > 75:
            self.intro(im, start - 75)
            return
        if start:
            slash(im, 782, 220, 356, 128, navy, 62)
            text(im, str(math.ceil(start / 25)), 960, 282, 94, gold, 0.5)
        elif t < 50 and self.race and not self.replay:
            slash(im, 822, 190, 276, 90, navy, 45)
            text(im, "GO!", 960, 234, 64, gold, 0.5)
        if not end:
            w = 490 if sub else 354
            slash(im, 960 - w // 2, 126, w, 78 if sub else 48, navy, 20)
            text(im, headline, 960, 151, 27, gold if k or elapsed < 90 else white, 0.5)
            if sub:
                text(im, sub, 960, 183, 19, white, 0.5, "Heavy")
            if k == 3:
                # Rear command indicator, not a modelled battery state.
                x = 960 + w // 2 - 13
                slash(im, x - 16, 126, 96, 48, navy, 14)
                cv.rectangle(im, (x + 7, 139), (x + 49, 161), white, 2, AA)
                cv.rectangle(im, (x + 49, 146), (x + 53, 154), white, -1, AA)
                cv.rectangle(
                    im,
                    (x + 10, 142),
                    (x + 23, 158),
                    mix(gold, colors[0], 0.5 + 0.5 * math.sin(t * 0.19)),
                    -1,
                    AA,
                )

        else:
            self.results(im, end)

    def intro(self, im, remaining):
        cards = [
            ("EARTH DASH", "Pick your champion. Who covers the most ground in 12.80 seconds?"),
            ("MOON BOUNCE", "At 40% gravity, the landing is the hard part."),
            ("BUTTER TRACK", "Just 25% grip. Who can turn a slide into a sprint?"),
            ("SLEEPY LEG", "Rear drive drops to 35%. The front leg has been notified."),
            ("THE MEDLEY", "You chose the Moon first. Can they stick the landing on ice?"),
            ("THE MEDLEY", "You chose ice first. Then the Moon. Fasten your whiskers."),
        ]
        if self.race:
            h, sub = cards[int(self.key)]
            kicker = "HEAT  0" + str(min(int(self.key) + 1, 5)) + "   /   05     /     12.8 SECOND CUP"
        if self.swap:
            h = names[self.donor] + " HANDS OVER"
            sub = f"At {self.a/100:.2f} s, Atlas and Jolt each drive a copy on dry ground and one on surprise ice."
            kicker = (
                "CONTROLLER SWAP   /   " + str(self.donor) + " OF 2     •     IDENTICAL STARTING POSES"
            )
        if self.ghost:
            kicker = "SIDE BY SIDE    /    SAME START, SAME BRAIN"
            h = "CATCH THE GHOST"
            sub = f"Two copies of {names[self.subject].title()}. Only the solid one gets ice. Which will travel farther?"
        if self.growth:
            kicker = "BLITZ    /    FOUR CHECKPOINTS"
            h = "LEARNING TO RUN"
            sub = "Same start, same clock. Watch the first six seconds, then the full final run."
        dx = -round(1800 * max(0, (remaining - 134) / 16) ** 3)
        slash(im, 130 + dx, 142, 1660, 232, navy, 96)
        for i, c in enumerate(colors):
            slash(im, 219 + dx + i * 34, 177, 57, 70, c, 32)
        text(im, kicker, 960 + dx, 184, 25, gold, 0.5)
        text(im, h, 960 + dx, 251, 68, white, 0.5)
        text(im, sub, 960 + dx, 326, 30, white, 0.5, "Heavy")

    def results(self, im, end):
        podium = self.key in ("4","5") and end > 115
        if podium:
            end -= 115
        dx = round(-1640 * max(0, 1 - end / 16) ** 3)
        slash(im, dx + 226, 142, 1468, 180, navy, 73)
        if self.race and not self.replay:
            text(
                im,
                (
                    (
                        "SHARED GOLD    /    TOTAL POINTS"
                        if sum(rank(self.record["points"]) == 1) > 1
                        else "FINAL PODIUM    /    TOTAL POINTS"
                    )
                    if podium
                    else "HEAT RESULT    /    RUNNING TOTAL"
                ),
                960 + dx,
                178,
                28,
                gold,
                0.5,
            )
            scores = self.record["points"] if podium else centimetres(self.dist[:, -1])
            places = rank(scores)
            for j, i in enumerate(order(scores)):
                place = places[i]
                x = dx + 600 + j * 360
                if podium:
                    # Ribbons fall into place in reverse order.
                    yy = 231 - round(21 * max(0, 1 - max(0, end - (2 - j) * 7 - 15) / 12) ** 2)
                    if end < (2 - j) * 7 + 15:
                        yy = -90
                    mx = x - 114
                    medal = [gold, ink("bfd9f2"), ink("e48e52")][place - 1]
                    for side in [-1, 1]:
                        poly(
                            im,
                            [
                                (mx, yy + 10),
                                (mx + side * 14, yy + 10),
                                (mx + side * 21, yy + 37),
                                (mx + side * 8, yy + 32),
                            ],
                            colors[i],
                        )
                    cv.circle(im, (mx, yy), 24, medal, -1, AA)
                    cv.circle(im, (mx, yy), 19, white, 1, AA)
                    text(im, str(place), mx, yy, 26, navy, 0.5, "Black")
                    text(im, names[i], x + 16, 232, 39, colors[i], 0.5)
                else:
                    text(im, f"{place}   " + names[i], x, 232, 39, colors[i], 0.5)
                text(
                    im,
                    (
                        f'{self.record["points"][i]:g} PTS'
                        if podium
                        else f'{centimetres(self.dist[i,-1]):.2f} m     /     {self.record["points"][i]:g} PTS'
                    ),
                    x,
                    281,
                    25,
                    white,
                    0.5,
                    "Heavy",
                )
            return
        if self.replay:
            h = margin(self.dist[:, -1], names, True)
            sub = "Distance at the horn decides the race."
        if self.ghost:
            gap = self.dist[0] - self.dist[1]
            h = gap_text(gap[-1], names[self.subject])
            sub = recovery_text(self.dist, self.b, names[self.subject]).replace("back at full power","back on dry ground")
        if self.swap:
            ds = self.dist[:, -1] - self.dist[:, self.a]
            h = names[self.donor] + " START    /    METRES AFTER THE SWAP"
            sub = "     •     ".join(
                f"{names[i+1]}   {ds[i]:.2f} dry   /   {ds[i+2]:.2f} test" for i in range(2)
            )
        if self.growth:
            h = "BLITZ    /    12.80 s ON EARTH"
            sub = "     •     ".join(
                f"{x:,} steps   {d:.2f} m" for x, d in zip([n*1536 for n in self.record["epochs"]], self.dist[:, -1])
            )
        text(im, h, dx + 960, 203, 36, gold, 0.5)
        text(im, sub, dx + 960, 263, 24, white, 0.5, "Heavy")


def rolling_speed(x):
    t = np.arange(x.shape[1])
    start = np.maximum(0, t - 40)
    return (x - x[:, start]) * 100 / np.maximum(1, t - start)


def airtime(contacts):
    hit = contacts.any(2)
    t = np.arange(hit.shape[1])
    return t - np.maximum.accumulate(np.where(hit, t, -1), axis=1)


def traces(im, data, i, t, base, cam, s, k, c):
    # Skids join contact sites only for contiguous contact on the same foot.
    if k in (2, 4):
        for foot in range(2):
            ticks = data["hits"][i, :, foot]
            for j in range(max(1, t - 94), t + 1):
                if not np.isfinite(ticks[j - 1 : j + 1]).all():
                    continue
                a, b = np.rint((ticks[j - 1 : j + 1] - cam) * s + 960).astype(int)
                z = base + 5 + 4 * foot
                strength = abs(data["slip"][i, j, foot]) if "slip" in data else 1
                if strength < 0.1:
                    continue
                shade = mix(ink("56bde6"), white, (1 - (t - j) / 95) * 0.95)
                cv.line(im, (a, z), (b, z), shade, round(min(5, 1 + strength)), AA)
    if k == 1:
        p = data["pose"][i]
        for j in range(t - 6, max(-1, t - 65), -6):
            x, z = p[j, 0].mean(0)
            x, y = round(960 + (x - cam) * s), round(base - z * s)
            if 0 < x < W and 0 < y < H:
                cv.circle(
                    im,
                    (x, y),
                    max(2, round(0.035 * s)),
                    mix(im[y, x], c, 0.85 * (1 - (t - j) / 70)),
                    -1,
                    AA,
                )


def ghost_layout(x, tape):
    event = int(np.max(tape))
    for i in range(len(names)):
        with np.load(f"cache/{event}-{i}-earth.npz") as earth, np.load(
            f"cache/{event}-{i}-current.npz"
        ) as race:
            for j in (0, 1):
                if np.array_equal(x[j], earth["x"]) and np.array_equal(x[1 - j], race["x"]):
                    return i, [j, 1 - j]
    raise ValueError("No matched control and athlete for this replay")
