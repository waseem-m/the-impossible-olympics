"""Broadcast art. Coordinates in output pixels unless marked as metres."""

import cv2 as cv, numpy as np, math, glob
from pathlib import Path
ART_ROOT=Path(__file__).resolve().parent
from PIL import ImageFont, ImageDraw, Image
from functools import lru_cache

cv.setNumThreads(1)
W, H = 1920, 1080
AA = cv.LINE_AA


def ink(code):
    return tuple(bytes.fromhex(code)[::-1])


navy = ink("041837")
black = ink("080f20")
gold = ink("ffcb3c")
white = ink("fbfcff")
colors = list(map(ink, ["ff722e", "28d5ff", "cb88ff"]))


def mix(a, b, r):
    return tuple(int(x * (1 - r) + y * r) for x, y in zip(a, b))


def point(x):
    return tuple(map(int, np.rint(x)))


def poly(im, pts, c):
    cv.fillConvexPoly(im, np.rint(pts).astype("int32"), c, AA)


def slash(im, x, y, w, h, c=navy, d=13):
    poly(im, [(x + d, y), (x + w, y), (x + w - d, y + h), (x, y + h)], c)


def blend(im, x, y, src, opacity=1):
    x, y = round(x), round(y)
    h, w = src.shape[:2]
    l, t, r, b = max(x, 0), max(y, 0), min(x + w, im.shape[1]), min(y + h, im.shape[0])
    if l >= r or t >= b:
        return
    s = src[t - y : b - y, l - x : r - x]
    roi = im[t:b, l:r]
    alpha = s[:, :, 3:].astype(np.float32) * (opacity / 255)
    roi[:] = roi + (s[:, :, :3].astype(np.float32) - roi) * alpha


@lru_cache(80)
def font(size, style):
    return ImageFont.truetype(str(ART_ROOT / "fonts" / ("Lato-" + style + ".ttf")), size)


@lru_cache(500)
def label(txt, size, c, style):
    f = font(size, style)
    l, t, r, b = f.getbbox(txt)
    a = Image.new("RGBA", (r - l + 4, b - t + 4), (*c, 0))
    ImageDraw.Draw(a).text((2 - l, 2 - t), txt, font=f, fill=(*c, 255))
    return np.asarray(a)


def text(im, txt, x, y, size, c=white, align=0, style="BlackItalic", alpha=1):
    obj = label(txt, size, c, style)
    blend(im, x - align * obj.shape[1], y - obj.shape[0] / 2, obj, alpha)


def reflect(a):
    return np.hstack([a, a[:, ::-1]])


@lru_cache(None)
def art(k):
    f = glob.glob(str(ART_ROOT / "assets" / "exec-") + ["b025", "034f", "168c", "f8ed", "0d12"][k] + "*")[0]
    a = cv.resize(cv.imread(f), (1672, 941))
    sky = cv.resize(a[:352], (1980, 404), interpolation=cv.INTER_CUBIC)
    rail = reflect(cv.resize(a[352:409], (1920, 66)))
    front = reflect(cv.resize(a[880:], (1920, 76)))
    rng = np.random.default_rng(801 + k)
    # Clean strips between the concept's lines, before the first lane's lettering.
    tex = reflect(a[427:466, :975])
    tex = np.vstack([tex, tex[::-1]])
    surface = np.tile(tex, (8, 1, 1))[:534].astype(float)
    # Broad bands of side lighting plus fine rubber grain or ice striations
    grain = rng.normal(0, 4, (534, 1950))
    for size, gain in [(10, 6), (65, 3), (440, 2)]:
        grain += cv.resize(rng.normal(0, gain, (size, size)), (1950, 534), interpolation=cv.INTER_CUBIC)
    y, x = np.mgrid[:534, :1950]
    glow = np.sin(y * 0.017 + x * 0.001) * 0.035 + 0.96 - 0.07 * (y / 534) + 0.05 * np.cos(x * 0.013)
    # Keep the reflections at the speed of the stands. Only grain and scratches travel with the ground.
    light = cv.GaussianBlur(surface.mean(axis=0, keepdims=True), (37, 1), 0)
    glow -= 0.065 * y / 534
    if k in (2, 3, 4):
        surface -= light * 0.86
        light *= 0.86
        if k in (2, 4):
            # Break up long vertical beams with a diffuse ice colour and fade with depth.
            diffuse = np.array([[[214, 161, 52] if k == 2 else [170, 77, 17]]], float)
            light = light * 0.55 + 0.45 * (diffuse * 0.86)
            surface -= np.array([[[0.0, 1.0, 10.0]]])
            surface += np.maximum(0, 1 - y[:, :, None] / 165) * (16 if k == 2 else 8)
            surface *= [1.07, 1.0, 0.78]
    else:
        light[:] = 0
    surface = surface * glow[:, :, None] + grain[:, :, None]
    if k in (2, 4):
        scratch = np.zeros(grain.shape, np.float32)
        for i in range(450):
            q = rng.integers([1950, 534])
            cv.line(
                scratch,
                tuple(q),
                tuple(q + rng.integers([-240, -50], [240, 50])),
                float(rng.uniform(4, 49)),
                1,
            )
        surface += scratch[:, :, None]
    # Blend the texture and reflection maps across their periodic boundary.
    for arr in (surface, light):
        fade = np.linspace(0, 1, 140)[None, :, None]
        arr[:, -140:] = arr[:, -140:] * (1 - fade) + arr[:, :140] * fade
    floor = np.uint8((surface[:, 140:] + 60).clip(0, 255))
    return sky, rail, floor, front, np.uint8(light[:, 140:].clip(0, 255))


def sample(a, x, scale=1):
    return cv.warpAffine(
        a,
        np.array([[1 / scale, 0, x], [0, 1.0, 0]]),
        (W, a.shape[0]),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_WRAP,
    )


def background(im, k, cam, scale, t, lanes, split=False):
    sky, rail, ground, front, light = art(k)
    pan = cam - 3
    im[:404] = sample(sky, 9 + 0.51 * pan)
    im[404:470] = sample(rail, 12 * pan)
    layer = sample(ground, (cam - 960 / scale) * 110, scale / 110)
    spec = sample(light, pan * 12)
    cv.addWeighted(layer, 1, cv.repeat(spec, 534, 1), 1, -60, im[470:1004])
    if split:
        im[470:737] = cv.subtract(
            sample(art(0)[2], (cam - 960 / scale) * 110, scale / 110)[:267], (60, 60, 60, 0)
        )
    im[1004:] = sample(front, (cam - 960 / scale) * 130, scale / 110)
    # Camera flashes in the stands
    for i in range(t // 7 - 3, t // 7 + 1):
        u = 1 - abs(t - 7 * i - 8) / 9
        if u < 0:
            continue
        x = int((i * 735 + 111) % 1812 - 0.51 * pan)
        y = 342 + i * 67 % 51
        cv.drawMarker(im, (x, y), white, cv.MARKER_STAR, int(22 * u), 1, AA)
        cv.circle(im, (x, y), round(4 * u), white, -1, AA)
    if k in (1, 2, 4):
        for i in range(120):
            x = int((i * 1234.3 - t * (0.2 + i % 5 * 0.12)) % 1930)
            y = int((i * 431.9 + (k != 1) * t * (0.4 + i % 4 * 0.29)) % (166 if k == 1 else 660))
            if split and y >= 470:
                continue
            if i % 14 == 0:
                cv.drawMarker(
                    im, (x, y), white, cv.MARKER_CROSS, round(7 + 4 * math.cos(t * 0.09 + i)), 1, AA
                )
            else:
                cv.circle(im, (x, y), 1, white, -1, AA)
    ends = np.linspace(485, 989, lanes + 1).astype(int)
    for n, y in enumerate(ends):
        cv.line(im, (0, y), (W, y), ink("fff3e6"), 4 if n else 2, AA)
    for tick in range(
        math.floor((cam - 960 / scale) / 2.5) - 1, math.ceil((cam + 960 / scale) / 2.5) + 2
    ):
        m = tick * 2.5
        x = round(960 + (m - cam) * scale)
        if m == 0:
            cv.line(im, (x, 480), (x, 991), white, 6, AA)
        else:
            for j, y in enumerate(ends[:-1]):
                z = round((y + ends[j + 1]) / 2)
                line = white if m % 5 == 0 else mix(tuple(map(int, im[z, x % W])), white, 0.52)
                cv.line(im, (x - 2, z + 11), (x + 2, z - 11), line, 4, AA)
        if m % 5 == 0 and m >= 0:
            slash(im, x - 45, 974, 90, 32, navy, 8)
            text(im, str(int(m)) + " M", x, 990, 20, gold if m == 0 else white, 0.5)
    return ends[1:] - 26


def cat(im, p, col, s, weak, t):
    """Joint caps and bodywork in local capsule frames, supersampled 3x."""
    s = max(1, s)
    lo = np.floor(p.min(axis=(0, 1)) - s * 0.44 - 4).astype(int)
    hi = np.ceil(p.max(axis=(0, 1)) + s * 0.44 + 4).astype(int)
    size = hi - lo
    obj = np.zeros((size[1] * 3, size[0] * 3, 4), np.uint8)
    a = (p - lo) * 3
    u = a[0, 0] - a[0, 1]
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    s *= 3

    def line(x, y, w, c):
        cv.line(obj, point(x), point(y), (*c, 255), max(1, round(w * s)), AA)

    def dot(x, r, c):
        cv.circle(obj, point(x), round(r * s), (*c, 255), -1, AA)

    def plate(q, b, w, c):
        line(q, b, w + 0.039, black)
        line(q, b, w, c)
        line(q, b, w * 0.56, mix(c, white, 0.09))

    for j in [2, 3, 5, 6]:
        c = col if j in (2, 5) else ink("46586c")
        plate(*a[j], 0.103, c)
    for j in (4, 7):
        plate(*a[j], 0.099, col)
        line(*a[j], 0.046, black)
    for j in (2, 3, 5, 6):
        dot(a[j, 0 if j < 5 else 1], 0.046, ink("243651"))
    h = a[1, 1]
    plate(*a[1], 0.128, col)
    head, tail = a[0]
    plate(tail, head, 0.145, col)
    line(tail - 0.047 * s * v, head - 0.047 * s * v, 0.017, mix(col, white, 0.66))
    for i in [-0.19, -0.095, 0]:
        start = tail + (head - tail) * (0.5 + i)
        line(start - s * (0.035 * u + 0.045 * v), start + s * (0.015 * u + 0.045 * v), 0.031, black)
    for j, x in enumerate([head, tail]):
        dot(x, 0.098, black)
        dot(x, 0.058, gold if weak and j else white)
    for z in [-0.125, 0.044]:
        pts = [
            h + s * (u * i + v * j)
            for i, j in [(z - 0.04, -0.068), (z - 0.07, -0.289), (z + 0.08, -0.081)]
        ]
        poly(obj, pts, (*col, 255))
        cv.polylines(obj, [np.int32(pts)], True, (*black, 255), max(2, int(0.016 * s)), AA)
    helm = h + 0.012 * s * u
    plate(helm - 0.038 * s * u, helm + 0.023 * s * u, 0.252, col)
    eye = h - 0.015 * s * v
    line(eye - 0.046 * s * u, eye + 0.155 * s * u, 0.127, black)
    dot(eye + 0.089 * s * u, 0.026, ink("fff400"))
    line(eye + 0.117 * s * u - 0.042 * s * v, eye + 0.142 * s * u - 0.027 * s * v, 0.013, white)
    return cv.resize(obj, tuple(size), interpolation=cv.INTER_AREA), lo


def runner(im, data, i, t, base, cam, scale, c, k, ghost=False):
    p = data["pose"][i, t] * [scale, -scale] + [960 - cam * scale, base]
    x = 960 + (data["x"][i, t] - cam) * scale
    z = max(0, base - p[:, :, 1].max())
    r = round(scale * 0.92)
    area = im[base - 14 : base + 15, max(0, int(x - r - 20)) : int(x + r + 20)]
    shade = area.copy()
    cv.ellipse(
        shade,
        (r + 20, 14),
        (max(8, round(r - z * 0.4)), max(3, round(0.074 * scale))),
        0,
        0,
        360,
        navy,
        -1,
        AA,
    )
    cv.addWeighted(shade, 0.54 if not ghost else 0.26, area, 0.46 if not ghost else 0.74, 0, area)
    sprite, lo = cat(im, p, c, scale, k == 3, t)
    if k in (2, 4):
        mirror = cv.resize(sprite[::-1], (sprite.shape[1], max(1, sprite.shape[0] // 3)))
        top = base + round((base - lo[1] - sprite.shape[0]) / 3)
        if top < base + 26:
            blend(im, lo[0], top, mirror[: base + 26 - top], 0.24)
    if not ghost:
        for j in range(max(0, t - (53 if k == 1 else 25)), t + 1):
            for h in range(2):
                m = data["hits"][i, j, h]
                if np.isnan(m):
                    continue
                age = t - j
                f = 1 - age / (54 if k == 1 else 26)
                for n in range(4 if k in (1, 2, 4) else 2):
                    dx = ((j * 71 + h * 29 + n * 67) % 101) / 101
                    px = round(960 + scale * (m - cam - age * (dx + 0.3) * 0.021))
                    py = round(base - scale * age * ((0.004 + n * 0.011 + dx * 0.004) * f))
                    if 0 <= px < W:
                        d = mix(im[py, px], ink("ffdf98") if k in (0, 3) else white, 0.88 * f)
                        if k in (2, 4):
                            cv.line(im, (px, py), (px + round(17 * dx), py + round(7 * dx)), d, 2, AA)
                        else:
                            cv.circle(
                                im,
                                (px, py),
                                max(1, round(scale * (0.012 if k == 1 else 0.046) * f)),
                                d,
                                -1,
                                AA,
                            )
    if ghost:
        sprite[:, :, :3] = cv.addWeighted(
            sprite[:, :, :3], 0.5, np.full_like(sprite[:, :, :3], (255, 250, 195)), 0.5, 0
        )
    blend(im, *lo, sprite, 0.64 if ghost else 1)
    if k == 3:
        hip = p[0, 1]
        for j in range(4):
            v = math.pi + (j - 1) * 0.45 + math.sin(t * 0.28 + j) * 0.25
            vec = np.array([math.cos(v), math.sin(v)]) * scale * 0.15
            pts = [
                hip + vec,
                hip + 1.66 * vec + [0, 4],
                hip + vec * 1.52 - [0, 3],
                hip + vec * (2.5 + 0.4 * math.cos(j + t * 0.32)),
            ]
            cv.polylines(im, [np.int32(pts)], False, gold, 3, AA)
            cv.polylines(im, [np.int32(pts)], False, white, 1, AA)
    return x, p
