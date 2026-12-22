"""Vector page furniture for the Academy study. Coordinates measured from the top."""

from math import ceil
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from academy.timetable import ARMS, plan

BASE = Path(__file__).resolve().parent
WIDTH, HEIGHT = A4
L, R = 42, round(WIDTH) - 42
WIDTH_IN = R - L
INK = "#0C2040"
NIGHT = "#06152E"
SUB = "#425877"
GRAY = "#6B7B92"
RULE = "#D5E0EB"
PAPER = "#F0F5FA"
CLOUD = "#B9D1E9"
WHITE = "#FFFFFF"
GOLD = "#FFD350"
BLUE = "#43DAF4"
ORANGE = "#FF8843"
LILAC = "#C88CFF"
TEAL = "#006E78"
WARM = "#AE4606"
VIOLET = "#7345AE"
TINT = "#FFF5D6"
PALE = "#E5F7F8"
MINT = "#41AF90"
FACES = {"reg": "Regular", "bold": "Bold", "blk": "Black", "race": "BlackItalic"}
NAMES = dict(
    zip(
        ARMS,
        ("Direct", "Progressive", "Academy", "Mixed", "Refreshers", "No vertical", "Run first"),
        strict=True,
    )
)
SKILLS = {
    "stand": "Balance",
    "recover": "Recover",
    "run": "Run",
    "up": "Vertical",
    "stride": "Moving",
    "low": "Low bars",
    "medium": "Medium",
    "race": "Race",
}
PALETTE = dict(
    zip(
        SKILLS,
        ("#3182CF", "#39B8D3", "#F47A42", "#8750CB", "#D57EC7", "#3BA882", "#90BB52", "#F4BF2B"),
        strict=True,
    )
)
TONE = dict(zip(ARMS, (INK, WARM, TEAL, VIOLET, "#9D355F", "#3569B0", "#497535"), strict=True))


def pct(v, d=1):
    return f"{v:.{d}%}"


def pp(v, d=1):
    return f"{100 * v:+.{d}f}" if abs(v * 100) >= 0.5 * 10**-d else f"{0:.{d}f}"


def split(words, face, sz, limit):
    parts = []
    current = ""
    for w in words.split():
        candidate = current + " " + w if current else w
        if fonts.stringWidth(candidate, face, sz) <= limit:
            current = candidate
        else:
            assert current and fonts.stringWidth(w, face, sz) <= limit, w
            parts.append(current)
            current = w
    if current:
        parts.append(current)
    return parts


class Sheet:
    def __init__(self, target):
        for code, name in FACES.items():
            fonts.registerFont(TTFont(code, str(BASE.parent / "stadium/fonts" / f"Lato-{name}.ttf")))
        self.c = Canvas(target, pagesize=A4, pageCompression=1, invariant=1)
        self.c.setTitle("The Olympic Academy | Learning to clear three hurdles")
        self.c.setAuthor("The Impossible Olympics")
        self.c.setSubject("Practice schedules, transfer and forgetting in bipedal locomotion")
        self.labels = 0
        self.page = 0

    def box(self, x, y, w, h, color=INK, r=0):
        assert w >= 0 and h >= 0
        self.c.setFillColor(HexColor(color))
        if r:
            self.c.roundRect(x, HEIGHT - y - h, w, h, r, fill=1, stroke=0)
        else:
            self.c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)

    def rule(self, x, y, X, Y, c=RULE, width=0.7, dash=None):
        self.c.setStrokeColor(HexColor(c))
        self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.line(x, HEIGHT - y, X, HEIGHT - Y)

    def dot(self, x, y, r, c):
        self.c.setFillColor(HexColor(c))
        self.c.circle(x, HEIGHT - y, r, stroke=0, fill=1)

    def word(self, x, y, s, size=10.8, col=INK, face="reg", align="l", limit=None):
        s = str(s)
        w = fonts.stringWidth(s, face, size)
        if limit is not None and w > limit + 0.02:
            raise ValueError(f"Page {self.page} / {s} / {w:.1f} exceeds {limit}")
        start = x - {"l": 0, "c": 0.5, "r": 1}[align] * w
        assert start >= 4 and start + w < WIDTH - 4 and y >= size and y < HEIGHT - 4, (
            self.page,
            start,
            y,
            s,
        )
        assert all(ord(char) in fonts.getFont(face).face.charWidths for char in s), s
        self.c.setFont(face, size)
        self.c.setFillColor(HexColor(col))
        self.c.drawString(start, HEIGHT - y, s)
        self.labels += 1
        return start + w

    def link(self, x, y, s, url, limit, size=10.4, col=TEAL):
        right = self.word(x, y, s, size, col, "bold", limit=limit)
        self.rule(x, y + 1.5, right, y + 1.5, col, 0.45)
        self.c.linkURL(url, (x, HEIGHT - y - 3, right, HEIGHT - y + size), relative=0, thickness=0)

    def lines(self, x, y, w, s, size=10.7, leading=14.8, col=SUB, face="reg", count=4):
        rows = split(s, face, size, w)
        if len(rows) > count:
            raise ValueError(
                f"Page {self.page} at {y} needs {len(rows)} lines, limit {count}. {rows}"
            )
        for j, t in enumerate(rows):
            self.word(x, y + leading * j, t, size, col, face, limit=w)
        return y + len(rows) * leading

    def logo(self, x, y, h=16):
        for k, color in enumerate((ORANGE, BLUE, LILAC)):
            u = x + k * h * 0.44
            p = self.c.beginPath()
            p.moveTo(u, HEIGHT - y - h)
            p.lineTo(u + h * 0.36, HEIGHT - y - h)
            p.lineTo(u + h * 0.79, HEIGHT - y)
            p.lineTo(u + h * 0.43, HEIGHT - y)
            p.close()
            self.c.setFillColor(HexColor(color))
            self.c.drawPath(p, fill=1, stroke=0)

    def start(self, n, chapter, title, lede):
        self.page = n
        self.c.bookmarkPage(f"p{n}")
        self.c.addOutlineEntry(title, f"p{n}")
        self.logo(L, 27, 14)
        self.word(L + 32, 38, "THE OLYMPIC ACADEMY", 9, INK, "blk")
        self.word(R, 38, chapter.upper(), 9, TEAL, "blk", "r", 300)
        self.rule(L, 51, R, 51)
        self.word(L, 91, title, 28, INK, "race", limit=WIDTH_IN)
        self.lines(L, 116, WIDTH_IN, lede, 12.2, 16, SUB, count=2)

    def end(self, note="Development study   /   Frozen mean policies at evaluation"):
        self.rule(L, 795, R, 795)
        self.word(L, 814, note, 8.6, SUB, "bold", limit=437)
        self.word(R, 814, f"{self.page:02d}   /   12", 9.2, INK, "blk", "r")
        self.c.showPage()

    def heading(self, y, label, detail=""):
        end = self.word(L, y, label, 15, INK, "blk", limit=WIDTH_IN)
        if detail:
            self.word(R, y, detail, 9.2, SUB, "bold", "r", R - end - 12)

    def call(self, y, h, title, info, accent=TEAL, fill=PALE, count=3):
        self.box(L, y, WIDTH_IN, h, fill, 7)
        self.box(L, y + 11, 3.4, h - 22, accent)
        self.word(L + 14, y + 21, title, 11.8, accent, "blk", limit=WIDTH_IN - 25)
        self.lines(L + 14, y + 39, WIDTH_IN - 28, info, 10.5, 14.0, INK, count=count)

    def header(self, y, columns, vals):
        self.box(L, y - 14, WIDTH_IN, 20, INK, 3)
        self.row(y, columns, vals, WHITE, "blk", 8.9)

    def row(self, y, columns, vals, color=INK, face="reg", size=10.4):
        prev = L - 3
        for i, (x, s) in enumerate(zip(columns, vals, strict=True)):
            text = str(s)
            align = "l" if i == 0 else "r"
            left = x if not i else x - fonts.stringWidth(text, face, size)
            assert left >= prev + 3, (self.page, y, "column", i, text, prev, left)
            c = color if isinstance(color, str) else color[i]
            prev = self.word(x, y, text, size, c, "bold" if i == 0 and face == "reg" else face, align)
        assert prev <= R + 1

    def plans(self, y, seed=3301):
        x, step = 135, (R - 135) / 128
        for k in range(5):
            place = x + step * 32 * k
            self.word(place, y + 6, str(k * 32), 8.3, SUB, "bold", "r" if k == 4 else "c")
            self.rule(place, y + 12, place, y + 158, RULE, 0.6)
        self.word(L, y + 6, "Coach", 9.2, SUB, "blk")
        for i, (a, name) in enumerate(NAMES.items()):
            Y = y + 14 + 21 * i
            self.word(L, Y + 10.3, name, 10.6, INK, "bold")
            current = plan(a, seed)
            j = 0
            for end in range(1, 129):
                if end == 128 or current[end] != current[j]:
                    self.box(x + j * step, Y, step * (end - j), 13, PALETTE[current[j]])
                    j = end
        at = L
        for key, name in SKILLS.items():
            self.box(at, y + 177, 7, 7, PALETTE[key], 1.2)
            at = self.word(at + 10, y + 184, name, 8.9, SUB, "bold") + 18
        assert at <= R + 25
        self.lines(
            L,
            y + 204,
            WIDTH_IN,
            "Each strip shows student 3301 from left to right. The shuffled units vary by seed. "
            "Gold always means the full event. Only Direct gets 128 units of it.",
            10,
            13,
            SUB,
            count=2,
        )


def nice(v, step):
    return max(step, ceil(v / step) * step)
