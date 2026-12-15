"""Live projection of MuJoCo capsule endpoints using the existing Stadium 2.7 artwork."""

from functools import lru_cache
from math import floor, ceil, sin
import cv2 as cv
import numpy as np
from art27 import (
    art,
    ink,
    mix,
    cat,
    point,
    blend,
    slash,
    poly,
    text,
    white,
    gold,
    black,
    colors,
    navy,
    AA,
)

TOP, LANE, WIDTH = 396, 182, 1920
BASES = [TOP + (i + 1) * LANE - 20 for i in range(3)]
LIME = ink("c7ff54")
DARK = ink("06172c")
MUTED = ink("adc3de")
BLUE = ink("173862")
AQUA = ink("59ecd9")


def label(im, s, x, y, size, color=white, align=0, face="Black"):
    text(im, s, x, y, size, color, align, face)


@lru_cache(5)
def layers(k):
    sky, rail, ground, _, light = art(k)
    # The crowd moves slowly. The track base follows the metre ticks.
    scene = cv.resize(sky, (1980, 340))
    flags = cv.resize(rail, (3840, 56))
    floor_map = cv.addWeighted(ground, 1, cv.repeat(light, ground.shape[0], 1), 1, -60)
    floor_map = cv.resize(floor_map, (floor_map.shape[1], LANE * 3))
    return scene, flags, floor_map


def preload():
    for k in range(5):
        layers(k)
    pool_background()


@lru_cache(30)
def smaller_floor(k, divisor):
    # Mip levels keep a hundred-second race inside OpenCV's fixed-point
    # coordinate range and filter texture aliasing when the pack spreads.
    src = layers(k)[2]
    return cv.resize(src, (src.shape[1] // divisor, src.shape[0]), interpolation=cv.INTER_AREA)


def tile(dst, src, offset):
    n = src.shape[1]
    i = int(round(offset)) % n
    end = min(dst.shape[1], n - i)
    dst[:, :end] = src[:, i : i + end]
    if end < dst.shape[1]:
        dst[:, end:] = src[:, : dst.shape[1] - end]


@lru_cache(1)
def pool_background():
    # Lines and lane floats are rendered separately at the live camera position.
    y, x = np.mgrid[0 : LANE * 3, 0:WIDTH]
    shade = 16 * np.sin(y * 0.019 + x * 0.005) + 13 * np.cos(y * 0.036 - x * 0.01)
    shimmer = np.sin(0.012 * x + 0.036 * y + np.sin(y * 0.033 + x * 0.021) * 2) * np.cos(
        0.03 * x - 0.051 * y + np.sin(0.04 * y)
    )
    shade += 28 * np.exp(-10 * abs(shimmer))
    return np.uint8(np.clip([169, 113, 2] + shade[:, :, None], 0, 255))


def backdrop(im, k, camera, scale, clock, pool):
    sky, rail, floor_map = layers(k)
    x0 = 1100 - camera * scale
    tile(im[:340], sky, 24 + camera * 0.35)
    tile(im[340:TOP], rail, camera * 11)
    ground = im[TOP : TOP + 3 * LANE]
    if pool:
        ground[:] = pool_background()
    else:
        # Sampling changes with scale so the grip texture never slides beneath stationary feet.
        # Wrap the source coordinate before OpenCV's fixed-point map conversion.
        # Unwrapped coordinates can exceed int16 over a long exhibition.
        original = floor_map.shape[1]
        if scale < 22:
            divisor = 2 ** int(np.log2(65 / scale))
            floor_map = smaller_floor(k, divisor)
        rate = (106 / scale) * (floor_map.shape[1] / original)
        shift = (-x0 * rate) % floor_map.shape[1]
        transform = np.array([[rate, 0, shift], [0, 1, 0]], np.float32)
        cv.warpAffine(
            floor_map,
            transform,
            (WIDTH, 3 * LANE),
            dst=ground,
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_WRAP,
        )
    if k in (1, 2, 4):
        for i in range(52):
            x = int((i * 945.63 - clock * (20 + 3 * (i % 9))) % 1920)
            y = int((i * 423.71 + clock * (8 + i % 8)) % 325)
            if i % 6:
                cv.circle(im, (x, y), 1, white, -1, AA)
            else:
                cv.drawMarker(
                    im, (x, y), white, cv.MARKER_CROSS, int(10 + 3 * sin(clock * 7 + i)), 1, AA
                )
    for i in range(4):
        y = TOP + LANE * i
        if pool:
            cv.line(im, (0, y), (1919, y), ink("073c68"), 10, AA)
            for j in range(-1, 123):
                x = round(j * 16 + x0 % 32)
                cv.line(im, (x, y), (x + 12, y), gold if j % 2 else white, 6, AA)
        else:
            cv.line(im, (0, y), (1919, y), ink("fff3e6"), 3, AA)
    im[945:978] = DARK
    step = 1 if scale >= 92 else 2 if scale >= 50 else 5 if scale >= 22 else 10
    if scale < 10:
        step = 20 if scale >= 5 else 50 if scale >= 2 else 100
    for j in range(floor(-x0 / scale / step) - 1, ceil((1920 - x0) / scale / step) + 1):
        m = j * step
        x = round(x0 + m * scale)
        if x < 300:
            continue
        if m == 0:
            cv.line(im, (x, TOP + 2), (x, TOP + 3 * LANE - 2), white, 5, AA)
        else:
            for y in BASES:
                cv.line(im, (x - 3, y - 61), (x + 3, y - 82), white, 3, AA)
                if scale > 30:
                    xx = round(x - step * scale / 2)
                    cv.line(im, (xx - 2, y - 66), (xx + 2, y - 76), white, 2, AA)
        if 358 < x < 1872:
            label(im, f"{m} m", x, 961, 21, gold if m == 0 else white, 0.5)
    im[978:] = navy


def bar(im, x, base, height, scale, hit, passed, caption=True):
    w = max(3, round(0.055 * scale))
    h = max(3, round(height * scale))
    y = base - h
    col = ink("ff8059") if hit else AQUA if passed else gold
    cv.rectangle(im, (x - w - 1, y - 1), (x + w + 1, base + 1), black, -1)
    cv.rectangle(im, (x - w, y), (x + w, base), col, -1)
    cv.line(im, (x - w, y), (x + w, y), white, 2)
    for dx in range(-w, w, 5):
        cv.line(im, (x + dx, base - 1), (x + min(w, dx + 3), y + 1), black, 1, AA)
    cv.line(im, (x - w - 4, base + 2), (x + w + 4, base + 2), col, 2, AA)
    if not caption:
        return
    # A suspended chevron marks the collision box. It never touches the obstacle.
    if hit or passed:
        label(im, "HIT" if hit else "CLEAR", x, base - 142, 18, white, 0.5)
    else:
        label(im, f"{round(height*100)} cm", x, base - 142, 18, white, 0.5)
    poly(im, [(x - 10, base - 125), (x + 10, base - 125), (x, base - 112)], col)


def plate(im, a, b, c, width):
    cv.line(im, point(a), point(b), black, width + 4, AA)
    cv.line(im, point(a), point(b), c, width, AA)
    cv.circle(im, point(a), max(2, round(width * 0.42)), white, -1, AA)


def biped(im, p, c, s, highlight_legs=False):
    width = max(3, round(s * 0.115))
    for i in (4, 5, 6, 1, 2, 3):
        tint = mix(c, DARK, 0.44) if i >= 4 else c
        if highlight_legs:
            tint = AQUA if i >= 4 else gold
        plate(im, *p[i], tint, width)
    plate(im, *p[0], c, max(width, round(0.22 * s)))
    head = p[0, 1]
    axis = head - p[0, 0]
    axis /= max(1, np.linalg.norm(axis))
    face = head + axis * 0.083 * s
    normal = np.array([-axis[1], axis[0]])
    r = max(4, round(s * 0.143))
    cv.circle(im, point(face), r + 2, black, -1, AA)
    cv.circle(im, point(face), r, c, -1, AA)
    cv.line(
        im,
        point(face - 0.055 * s * normal),
        point(face + 0.105 * s * normal),
        black,
        max(2, round(0.10 * s)),
        AA,
    )
    cv.circle(im, point(face + 0.075 * s * normal), max(1, round(s * 0.023)), gold, -1, AA)


def swimmer(im, p, c, s, centre):
    for i in (2, 1, 0):
        plate(im, *p[i], mix(c, DARK, 0.18 * i), max(4, round(0.2 * s)))
    # The front end of the torso is farthest from the hinge between the first two links.
    q = p[0]
    front = q[np.linalg.norm(q[:, None, :] - p[1][None, :, :], axis=2).min(axis=1).argmax()]
    cv.circle(im, point(front), max(3, round(0.1 * s)), black, -1, AA)
    cv.circle(im, point(front), max(1, round(0.043 * s)), white, -1, AA)
    cv.drawMarker(im, point(centre), gold, cv.MARKER_CROSS, 19, 3, AA)


def robot(im, p, c, s, x, base, weak, clock, ghost=False):
    h = max(0, base - p[:, :, 1].max())
    cv.ellipse(
        im,
        (round(x), base + 2),
        (max(4, round(s * 0.81 - h * 0.3)), max(2, round(s * 0.047))),
        0,
        0,
        360,
        mix(navy, white, 0.5) if ghost else mix(navy, black, 0.2),
        -1,
        AA,
    )
    sprite, lo = cat(im, p, c, s, weak, int(clock * 100))
    blend(im, *lo, sprite, 0.46 if ghost else 1)
    if weak and not ghost:
        a = p[0, 1]
        for i in range(3):
            theta = 2.79 + i * 0.42 + sin(clock * 26) * 0.2
            v = np.array([np.cos(theta), np.sin(theta)]) * s * 0.16
            cv.line(im, point(a + v), point(a + v * 1.74), gold, 3, AA)


def closeup(im, pose, x, base, color, scale, weak, sec):
    """Magnified pose and pointer. The scaled runner stays on the track below."""
    cx = int(np.clip(x, 445, 1800))
    cy = base - 106
    low, high = pose.min(axis=(0, 1)), pose.max(axis=(0, 1))
    size = min(72, 155 / (high[0] - low[0] + .55), 87 / (high[1] - low[1] + .55))
    p = (pose - (low + high)*.5) * [size, -size] + [cx + 14, cy]
    slash(im, cx-106, cy-47, 212, 94, DARK, 15)
    slash(im, cx-106, cy+44, 198, 3, color, 1)
    zoom = f"{size/scale:.1f}×"
    label(im, zoom, cx-88, cy-29, 16, white)
    sprite, lo = cat(im, p, color, size, weak, int(sec*100))
    blend(im, *lo, sprite, 1)
    tip = min(base-11, round(base-high[1]*scale-9))
    if tip > cy+48:
        cv.line(im, (cx, cy+46), (round(x), tip), DARK, 5, AA)
        cv.line(im, (cx, cy+46), (round(x), tip), color, 2, AA)


def race_camera(lo, hi, height_limit, dt, previous, size):
    """A shared 40 m start, then a damped pan using only the current field.

    Pixel 384 clears the name strip. Show a leader moving toward 1,560 px
    until 24.5 m. Ease into pursuit there and widen for lagging bodies.
    The hard boundaries take precedence on knockbacks or high jumps.
    """
    span=hi-lo
    cap=min(48.,height_limit,1420/(span+3.4))
    s=cap if size is None else min(cap,size+3*dt)
    home=(1100.-384.)/48
    desired=max(home,hi-460./s)
    move=desired if previous is None else previous+(desired-previous)*(1.-np.exp(-1.55*dt))
    cam=float(np.clip(move,hi+1.2-710./s,lo-1.1+774./s))
    return cam,s


def fall_position(p):
    """Keep the whole fallen walker clear of the score strip and right edge."""
    if p[:, :, 0].min() < 345:
        return "Fall to the left"
    if p[:, :, 0].max() > WIDTH - 16:
        return "Fall to the right"
    return None


class Track:
    def __init__(self):
        self.cam = None
        self.scale = None
        self.clock = None

    def draw(self, im, heat, show_ghosts):
        mode, sec = heat.plan.mode, heat.seconds
        swim, bip = mode == "Swimmer", mode in ("Biped", "Legs", "Partner")
        ghosts = heat.ghosts if show_ghosts else []
        lanes = heat.lanes + ghosts
        poses = [lane.pose() for lane in lanes]
        xx = [lane.x for lane in lanes]
        if bip and heat.plan.seconds >= 20:
            # A fallen walker never moves again. Its distance remains in the
            # scoreboard while the camera stays with those still competing.
            xx = [lane.x for lane in lanes if not lane.fallen] or [
                max(lanes, key=lambda lane: lane.e.t).x
            ]
        lo, hi = min(xx), max(xx)
        # A single horizontal origin and zoom, independent of finish order and future trajectories.
        max_s = 112 if not heat.pilot else (64 if swim else 80)
        radius = 2.2 if swim else 1.2
        width = max(1420 / max_s, hi - lo + 2 * radius + 1.0)
        limit = min(max_s, 1420 / width)
        if not heat.pilot:
            limit = min(limit, 143 / max(1.0, max(np.max(p[:, :, 1]) for p in poses) + 0.22))
        elif swim:
            limit = min(limit, 148 / max(1.0, max(np.ptp(p[:, :, 1]) for p in poses) + 0.25))
        elif bip:
            limit = min(limit, 144 / max(1.0, max(np.max(p[:, :, 1]) for p in poses) + 0.22))
        dt = 0 if self.clock is None else max(0.0, sec - self.clock)
        self.clock = sec
        old_size,old_cam=self.scale,self.cam
        self.scale = s = limit if self.scale is None else min(limit, self.scale + 18 * dt)
        lead = max(0, 1420 / s - (hi - lo) - 2 * radius)
        target = (lo + hi) / 2 + 0.32 * lead
        track = target if self.cam is None else self.cam + (target - self.cam) * (1 - np.exp(-6 * dt))
        self.cam = float(np.clip(track, hi + radius - 710 / s, lo - radius + 710 / s))
        if not heat.pilot and heat.plan.seconds>=20:
            self.cam,self.scale=race_camera(lo,hi,limit,dt,old_cam,old_size)
            s=self.scale
        origin = 1100 - self.cam * s
        k = 4 if swim else heat.world
        if k == 2 and heat.plan.mode == "Medley":
            k = 4
        backdrop(im, k, self.cam, s, sec, swim)
        for i, base in enumerate(BASES):
            lane = heat.lanes[i]
            last_label = 324
            for j, (x, h) in enumerate(heat.plan.obstacles):
                pos = round(origin + x * s)
                if 345 < pos < 1930:
                    caption = pos-last_label >= 70 and pos < 1888
                    if s < 22 and abs(pos - np.clip(origin + lane.x*s, 445, 1800)) < 145:
                        caption = False
                    bar(im, pos, base, h, s, j in lane.hits, j in lane.passed, caption)
                    if caption:
                        last_label = pos
            axis_y = base
            if swim:
                # Overhead lateral tracking, with the same horizontal world scale.
                ymin, ymax = poses[i][:, :, 1].min(), poses[i][:, :, 1].max()
                axis_y = base - 71 + (ymin + ymax) * 0.5 * s

            offset = np.array([origin, axis_y])
            if ghosts and abs(ghosts[i].x - lane.x) > 0.01:
                pg = poses[3 + i] * [s, -s] + offset
                robot(im, pg, white, s, origin + ghosts[i].x * s, base, False, sec, True)
            if swim:
                # All pool robots keep the same physical scale, even when rotating.
                p = poses[i] * [s, -s] + offset
                # The original swimmer scores its root. The gold cross must still
                # follow the physical center of mass in the body's draw coordinates.
                center = offset + (lane.visual.subtree_com[1, :2] -
                                   [lane.origin_x, lane.e.y0]) * [s, -s]
                swimmer(im, p, colors[i], s, center)
            else:
                p = poses[i] * [s, -s] + offset
                if bip:
                    where = fall_position(p) if lane.fallen else None
                    if where:
                        slash(im, 352, base-100, 330, 58, DARK, 22)
                        label(im, where, 517, base-72, 24, MUTED, .5)
                    else:
                        biped(im, p, colors[i], s, highlight_legs=mode in ("Legs", "Partner") and i == 2)
                else:
                    c = colors[heat.drivers[i]]
                    robot(im, p, c, s, origin + lane.x * s, base, heat.world == 3, sec)
                    for cx in lane.contact_x:
                        q = round(origin + cx * s)
                        cv.line(im, (q - 6, base + 2), (q + 6, base + 2), gold, 2, AA)
                    if s < 22 and heat.plan.seconds >= 20 and p[:,:,1].min() > base-55:
                        closeup(im, poses[i], origin + lane.x*s, base, c, s, heat.world==3, sec)
        return self.cam, s
