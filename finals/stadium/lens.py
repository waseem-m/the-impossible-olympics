"""Synchronised replay pairs. The white/upper runner is the control."""

from broadcast import *
import csv
from functools import lru_cache


@lru_cache(None)
def table():
    with open("measurements.csv") as f:
        return {(int(r["event"]), r["athlete"], r["case"], r["phase"]): r for r in csv.DictReader(f)}


class Lens:
    def __init__(self, k, runner=1, slow=False):
        self.k = k
        self.replay = slow
        self.chapter = 0
        self.swap = self.ghost = False
        self.actors = [0, 1]
        self.runner = runner
        self.name = names[runner]
        self.cases = ["earth", "current"]
        self.a, self.b = [info[str(k)][key] * 5 for key in ["a", "b"]]
        self.changes = [self.a, self.b]
        self.percent = [100, PERCENT[k]]
        rr = []
        self.stats = []
        for case in self.cases:
            prefix = "cache"
            rr.append(dict(np.load(f"{prefix}/{k}-{self.runner}-{case}.npz")))
            self.stats.append(table()[k, self.name.title(), case, "during"])
        assert np.array_equal(rr[0]["q"][: self.a + 1], rr[1]["q"][: self.a + 1])
        self.data = {field: np.stack([r[field] for r in rr]) for field in rr[0]}
        self.worlds = self.data["world"][1]
        self.dist = self.data["x"]
        self.air = airtime(self.data["contact"])
        self.speed = rolling_speed(self.dist)
        self.units = ["", "GRAVITY", "GRIP", "REAR DRIVE"][k]
        self.cam, self.scale = camera(self.dist, 139 if k == 1 else 165)
        self.scale = np.minimum(self.scale, 150)
        self.lo, self.hi = self.a - 150, self.b + 200
        if slow:
            if k == 1:
                if runner == 1:
                    contact = self.data["contact"][1, self.a : self.b].any(axis=1)
                    edge = np.flatnonzero(np.r_[True, contact, True])
                    i = np.argmax(np.diff(edge))
                    centre = self.a + (edge[i] + edge[i + 1]) // 2
                    self.lo, self.hi = centre - 80, centre + 80
                else:
                    inverted = np.flatnonzero(np.cos(self.data["q"][1, :, 2]) < 0)
                    self.lo, self.hi = max(0, inverted[0] - 58), min(1279, inverted[-1] + 95)
            elif k == 2:
                centre = (self.a + self.b) // 2
                self.lo, self.hi = centre - 80, centre + 80
            else:
                self.lo, self.hi = self.a - 20, self.a + 140
            mid = self.dist.mean(0)
            self.cam = gaussian_filter1d(mid, 20) + 0.3
            self.scale[:] = min(
                144,
                695 / abs(self.dist[:, self.lo : self.hi + 1] - self.cam[self.lo : self.hi + 1]).max(),
            )
        if k == 1:
            high = self.data["pose"][:, self.lo : self.hi + 1, :, :, 1].max() + 0.32
            self.scale = np.minimum(self.scale, min(117, 216 / high))

    def frame(self, t, start=0, end=0):
        im = np.empty((H, W, 3), np.uint8)
        s, cam = self.scale[t], self.cam[t]
        active = self.a <= t < self.b
        k = self.k if active else 0
        bases = background(im, k, cam, s, t, 2, True)
        for j, base in enumerate(bases):
            w = int(self.data["world"][j, min(t, 1279)])
            c = colors[self.runner] if j else white
            if w and not end:
                traces(im, self.data, j, t, base, cam, s, w, c)
            x, p = runner(im, self.data, j, t, base, cam, s, c, w, j == 0)
            if end:
                continue
            if self.k == 1:
                px = int(x + 0.95 * s)
                y = int(base - s * self.data["z"][j, t])
                cv.line(im, (px, base), (px, y), navy, 4, AA)
                cv.line(im, (px, base), (px, y), gold, 2, AA)
                for z in (y, base):
                    cv.line(im, (px - 6, z), (px + 6, z), gold, 3, AA)
            if self.k == 2:
                # Each ground tick is the actual site of contact. Its length indicates
                # absolute material-point speed, capped at 5 m/s, not distance travelled.
                for foot in range(2):
                    for u in range(max(0, t - 55), t + 1):
                        hit = self.data["hits"][j, u, foot]
                        if not np.isfinite(hit):
                            continue
                        px = round(960 + s * (hit - cam))
                        py = base + 8 + foot * 7
                        if not 0 <= px < W:
                            continue
                        v = self.data["slip"][j, u, foot]
                        q = px + round(14 * np.clip(v, -5, 5))
                        fade = 1 - (t - u) / 56
                        cv.line(im, (px, py), (q, py), mix(im[py, px], navy, fade), 7, AA)
                        cv.line(im, (px, py), (q, py), mix(im[py, px], gold, fade), 3, AA)
                    m = self.data["hits"][j, t, foot]
                    if np.isfinite(m):
                        cx = round(960 + s * (m - cam))
                        cv.circle(im, (cx, base), 13, navy, 4, AA)
                        cv.circle(im, (cx, base), 13, gold, 2, AA)
            label = "GHOST" if not j else self.name
            value = self.percent[j] if active else 100
            tx = 22
            if j == 1:
                tx = W - 396
            y = base - 192
            slash(im, tx, y, 375, 49, navy, 16)
            text(im, label, tx + 23, y + 24, 25, c)
            text(im, f"{value}%  {self.units}", tx + 345, y + 24, 23, gold, 1)
            if self.k == 1:
                detail = f'{self.data["z"][j,t]:.2f} m   •   ' + (
                    f"AIR   {self.air[j,t]/100:.2f} s" if self.air[j, t] else "CONTACT"
                )
            elif self.k == 2:
                end_tick = min(t + 1, self.b) if t < self.b else t + 1
                begin = max(0, t - 99) if not active else self.a
                if t >= self.b:
                    begin = max(begin, self.b)
                slips = abs(self.data["slip"][j, begin:end_tick])
                detail = (
                    f"MEDIAN SLIP    {np.nanmedian(slips):.2f} m/s"
                    if np.isfinite(slips).any()
                    else "WAITING FOR CONTACT"
                )
            else:
                detail = f"{self.speed[j,t]:z.2f} m/s     •     {self.dist[j,t]:.1f} m"
            slash(im, tx + 4, y + 49, 330, 41, navy)
            text(im, detail, tx + 166, y + 69, 22, white, 0.5, "Heavy")
        slash(im, -90, 0, 951, 110, navy, 61)
        for j, c in enumerate(colors):
            slash(im, 33 + 33 * j, 20, 52, 57, c, 29)
        text(
            im,
            "PHOTO LAB   /   SAME START",
            169,
            35,
            39,
        )
        text(im, self.name + "    /    " + titles[self.k], 169, 77, 25, gold)
        badge(im)
        slash(im, 1500, 0, 470, 70, navy, 32)
        if end:
            text(im, f"WINDOW    {self.a/100:.2f} – {self.b/100:.2f} s", 1720, 34, 26, gold, 0.5)
            self.card(im)
        else:
            text(im, "REPLAY   ½×" if self.replay else "RACE TIME", 1557, 34, 21, gold)
            text(im, f"{t/100:05.2f} s", 1888, 34, 35, white, 1, "Black")
            phase = (
                "SAME START"
                if t < self.a
                else (
                    "RESTORED"
                    if not active
                    else ["", "WATCH THE LANDINGS", "WATCH THE FEET", "WATCH THE GAP"][self.k]
                )
            )
            slash(im, 685, 139, 550, 75, navy, 35)
            text(
                im,
                "WATCH THE ROTATION" if self.runner == 2 and active else phase,
                960,
                164,
                27,
                gold,
                0.5,
            )
            hint = [
                "",
                "Vertical line measures torso height",
                "Gold streaks show slip speed",
                "Speed over the last 0.40 s",
            ][self.k]
            if self.runner == 2 and active:
                hint = "Same controller, same starting pose"
            text(im, hint, 960, 195, 20, white, 0.5, "Heavy")
        return im

    def card(self, im):
        slash(im, 223, 137, 1474, 194, navy, 75)
        text(im, "FULL INTERVENTION   /   " + self.name, 960, 175, 24, gold, 0.5)
        for j, r in enumerate(self.stats):
            x = 640 + 640 * j
            label = "GHOST" if not j else self.name
            text(im, f"{label}    /    {self.percent[j]}% {self.units}", x, 226, 30, white, 0.5)
            if self.k == 1:
                summary = f'{float(r["longest_air_s"]):.2f} s longest flight   •   {float(r["peak_height"]):.2f} m peak'
            elif self.k == 2:
                summary = (
                    f'{float(r["slip_mps"]):.2f} m/s median slip   •   {float(r["metres"]):.2f} m run'
                )
            else:
                summary = f'{float(r["speed"]):.2f} m/s mean   •   {float(r["metres"]):.2f} m run'
            if self.k == 2:
                speeds = abs(self.data["slip"][j, self.a : self.b])
                med = [f"{np.nanmedian(s):.2f} m/s" if np.isfinite(s).any() else "no contact" for s in speeds.T]
                text(im, summary, x, 265, 24, gold, 0.5, "Heavy")
                text(
                    im,
                    f"Rear   {med[0]}      Front   {med[1]}",
                    x,
                    300,
                    22,
                    white,
                    0.5,
                    "Heavy",
                )
            else:
                text(im, summary, x, 278, 26, gold, 0.5, "Heavy")


def pair_frames(k, runner=1, slow=False):
    h = Lens(k, runner, slow)
    if slow:
        for t in range(h.lo, h.hi):
            yield h, t, 0, 0
        for j in range(1, 126):
            yield h, h.hi, 0, j
    else:
        for t in range(h.a - 150, h.b + 200, 2):
            yield h, t, 0, 0
        for j in range(1, 141):
            yield h, h.b + 200, 0, j
