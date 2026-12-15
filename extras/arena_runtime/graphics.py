"""Stadium art, typography and interaction regions at a logical 1920 × 1080."""
from functools import lru_cache
import cv2 as cv
import numpy as np

from art27 import AA, ink, mix, slash, colors, navy, gold, white
from lens_extra import COLD as COLD, MINT as MINT, LILAC as LILAC, RED as RED, typefit as label, athlete
from track import layers, robot
from arena_runtime.settings import DEFAULT, GROUND, WATER, Ticket
from arena_runtime.race import Race

NIGHT = ink("051126")
STEEL = ink("183458")
PANEL = ink("0c2344")
QUIET = ink("98b4d4")
CARD = ink("112c51")
LIGHT = ink("224876")
INK = ink("041730")
GREEN = ink("9efa99")
NAMES = {"cat":"Mechanical cat", "walk":"Biped", "pool":"Swimmer"}
SCENES = dict(earth=0, moon=1, ice=2, leg=3, mix=4, hurdles=0, pool=0)
GAUGE = dict(gravity="Gravity", grip="Friction", drive="Leg drive",
             density="Density", viscosity="Viscosity", current="Current")


def fill(im, x, y, w, h, color):
    if w <= 0 or h <= 0:
        return
    cv.rectangle(im, (int(x), int(y)), (int(x+w-1), int(y+h-1)), color, -1)


def border(im, x, y, w, h, color, thick=2):
    cv.rectangle(im, (int(x), int(y)), (int(x+w-1), int(y+h-1)), color, thick, AA)


@lru_cache(64)
def button_image(title, box, bg, c, size, face):
    """The complete opaque button is independent of the scene underneath."""
    x,y,w,h=box
    # Preserve rounding to even when the label starts at a half-pixel.
    dx,dy=x%2,y%2
    a = np.empty((h+dy,w+dx,3),np.uint8)
    fill(a,0,0,w+dx,h+dy,bg)
    label(a,title,dx+w/2,dy+h/2,size,c,.5,face,w-17)
    return a[dy:,dx:]


def pill(im, caption, x, y, w, h, color=navy, fg=white, size=23, face="BlackItalic"):
    slash(im, x, y, w, h, color, min(14, h//3))
    label(im, caption, x+w/2, y+h/2, size, fg, .5, face, w-28)


def word(v, name):
    return f"{v/100:+.2f} m/s" if name == "current" else f"{v}%"


def describe(knobs, wet=False, short=False):
    active = []
    for name in (WATER if wet else GROUND):
        value = getattr(knobs, name)
        if value != getattr(DEFAULT, name):
            lead = {"gravity":"G","grip":"Grip","drive":"Drive","viscosity":"Visc."}.get(
                name, GAUGE[name]) if short else GAUGE[name]
            active.append(lead + " " + word(value, name))
    return "   /   ".join(active) or ("Still water" if wet else "Earth")


def logo(im, title, subtitle="THE IMPOSSIBLE OLYMPICS", w=830, h=139):
    skew = h//2
    slash(im, -80, -2, w+80, h+4, gold, skew)
    slash(im, -80, -2, w+74, h-2, navy, skew)
    for i, color in enumerate(colors):
        slash(im, 33+i*34, h*.22, 51, h*.53, color, 31)
    label(im, subtitle, 174, h*.29, round(h*.23), white, 0, "BlackItalic", w-260)
    label(im, title, 173, h*.67, round(h*.35), gold, 0, "BlackItalic", w-265)


@lru_cache(5)
def background(k):
    sky, rail, _ = layers(k)
    im = np.full((1080,1920,3), NIGHT, np.uint8)
    # Crop the static title and concept legend out of the source illustration.
    im[:282] = cv.resize(sky[90:], (1920,282), interpolation=cv.INTER_AREA)
    im[282:313] = cv.resize(rail[:,:1920], (1920,31))
    # Darken only the lower edge to keep small titles clear of the artwork.
    grad = np.linspace(0, 1, 117, dtype=np.float32)[:,None,None]
    im[196:313] = im[196:313]*(1-grad) + np.array(NIGHT)*grad
    return im


def draw_body(im, body, pose, dist, y, x, base, scale, c, t=0., weak=False):
    # Centre swimmers on their COM vertically. Never alter the horizontal scale.
    p = (pose - [dist, y]) * [scale, -scale] + [x, base]
    if body == "cat":
        robot(im, p, c, scale, x, base, weak, t)
    else:
        athlete(im, body, p, c, scale, base, (x, base) if body == "pool" else x, t, weak)
    return p


class Canvas:
    def __init__(self, registry):
        self.registry = registry
        self.cursor = (-1, -1)
        self.regions = []
        self.portraits = {}

    def portrait(self, body):
        # Body icons use a separate 400 ms pose in regular conditions. Nothing
        # is computed ahead for the audience's race, which always starts at reset.
        if body in self.portraits:
            return self.portraits[body]
        name = {"cat":"Blitz","walk":"Stride","pool":"Centre"}[body]
        ticket = Ticket(event="pool" if body=="pool" else "earth", names=(name,), key=380001)
        model = Race(ticket, self.registry)
        model.advance(400)
        self.portraits[body] = model.lanes[0].shape(model.ms)
        return self.portraits[body]

    def icon(self, body, x, y, scale, color):
        shape = self.portrait(body)
        a = shape.min((0,1))
        b = shape.max((0,1))
        move, lift = .5*(a+b)
        draw_body(self.im, body, shape, move, 0., x, round(y+lift*scale), scale, color)

    def begin(self, k=None):
        self.regions = []
        self.im = np.empty((1080,1920,3),np.uint8) if k is None else background(k).copy()
        return self.im

    def region(self, box, action, *args):
        self.regions.append((box,(action,*args)))
        x,y,w,h = box
        a,b = self.cursor
        return x <= a < x+w and y <= b < y+h

    def target(self, x, y):
        for (a,b,w,h), action in reversed(self.regions):
            if a <= x < a+w and b <= y < b+h:
                ratio = (x-a)/w
                if action[0] == "seek":
                    return ("seek",ratio)
                if action[0] == "scale":
                    key, lo, hi = action[1:]
                    return ("value",key,round(lo+(hi-lo)*ratio))
                return action
        return None

    def button(self, title, box, action, *args, bg=STEEL, c=white, size=25,
               accent=None, on=False, disabled=False, face="Black"):
        x,y,w,h = box
        hot = False if disabled else self.region(box, action,*args)
        if disabled:
            bg,c = PANEL,QUIET
        elif on:
            bg,c = accent or gold,INK
        elif hot:
            bg = mix(bg,white,.20)
        self.im[y:y+h,x:x+w] = button_image(title,box,bg,c,size,face)
        if not on and not disabled and accent:
            fill(self.im, x, y+h-4, w, 4, accent)
        if hot:
            border(self.im,*box,white,2)

    def note(self, d, y=898):
        if d.notice > 0:
            pill(self.im,d.message,280,y,1360,58,gold,navy,26)
