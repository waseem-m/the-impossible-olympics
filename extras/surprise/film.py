"""Three unannounced medley runs from the first registered reset, signed against receipts."""
from argparse import ArgumentParser
from pathlib import Path
import json
from statistics import mean

import cv2 as cv
import numpy as np
import torch

from academy.cinema import verify_film, output
from arena_runtime.surface import scene, digits
from art27 import ink, navy, white, gold, slash, AA, poly
from lens_extra import typefit as text, athlete, COLD, RED, MINT
from meet import capsules
from track import race_camera, BASES
from surprise import course as c, learner as l, pilot as p, rotation as r, check as ck

SEED = 9511
KEY = 9503000
ROLES = (("dark", "Dark", "Gauge off"), ("coach", "Student", "Taught by Switch"),
         ("present", "Informed", "Gauge on"))
TINT = (ink("ff8951"), ink("dca3ff"), ink("52dfff"))
DARK = ink("06142e")
FPS = 50
LEAD = 190
EVENT = "mix"
PACK = c.RECORD / "example"


def release():
    """Pack only the public adaptation network, never the archive or optimizer."""
    tag = f"{r.PHASE}-{SEED}-coach"
    folder = c.RECORD / r.PHASE / tag
    src = p.MODELS / tag / f"{SEED}-coach" / f"{r.ROUNDS}.pt"
    proof = json.loads((folder / "complete.json").read_bytes())
    assert c.sha(src) == proof["fit"]["final"]
    params = torch.load(src, map_location="cpu", weights_only=True)
    PACK.mkdir(parents=True, exist_ok=False)
    out = PACK / "student.npz"
    with out.open("xb") as f:
        np.savez_compressed(f, **{k: v.numpy() for k, v in params.items()})
    c.note(PACK / "weight.json", dict(original=c.sha(src), digest=c.sha(out), key=KEY, seed=SEED))


def load():
    proof = json.loads((PACK / "weight.json").read_bytes())
    file = PACK / "student.npz"
    assert c.sha(file) == proof["digest"] and proof["key"] == KEY and proof["seed"] == SEED
    ask = l.Net(True)
    with np.load(file, allow_pickle=False) as data:
        ask.load_state_dict({k: torch.tensor(v) for k, v in data.items()})
    return ask.eval(), proof["original"]


def replay(mode, controller, key, root, phase):
    e = c.environment()
    schedule = c.plan(EVENT, key)
    c.reset(e, key, schedule)
    q = [e.data.qpos.copy()]

    def sample(sim, step):
        assert step == len(q)
        q.append(sim.data.qpos.copy())

    e.tap = sample
    if mode == "coach":
        row, _ = p.deploy(e, controller, key, EVENT)
    else:
        row = c.native(e, mode, EVENT, key)
    path = root / f"{phase}-{SEED if mode == 'coach' else 0}-{mode}" / "runs.csv"
    wanted = next(t for t in ck.read(path) if int(t["key"]) == key and t["event"] == EVENT)
    for k in ("start", "whole", "schedule", "metres", "stop", "finish"):
        assert str(row[k]) == wanted[k], (mode, k, row[k], wanted[k])
    assert e.t * 4 + 1 == len(q)
    native = c.mujoco.MjData(e.model)
    q = np.asarray(q)
    # A frame every 20 ms on the actual 2 ms clock, including the terminal pose.
    indices = np.minimum(np.arange(1001) * 10, len(q) - 1)
    poses = []
    for i in indices:
        native.qpos[:] = q[i]
        c.mujoco.mj_fwdPosition(e.model, native)
        poses.append(capsules(e.model, native, e.ids, [0, 2], [e.x0, 0.]))
    points = np.asarray(poses)
    x = q[indices, 0] - e.x0
    assert x[-1] == row["metres"] and np.isfinite(points).all()
    e.close()
    return (x, points), dict(role=mode, **row, poses=c.sha256(q.tobytes()).hexdigest())


def ease(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def title(im, x, y, words, size, color, width, align=0, face="BlackItalic"):
    text(im, words, x, y, size, color, align, face, width)


def bar(im, x, y, w, h, bg):
    cv.rectangle(im, (x, y), (x + w - 1, y + h - 1), bg, -1)


class BlindMedley:
    name = "The_Blind_Medley"

    def __init__(self):
        model, sha = load()
        key, phase, root = KEY, r.PHASE, c.RECORD / r.PHASE
        proof = json.loads((root / f"{phase}-{SEED}-coach" / "complete.json").read_bytes())
        assert proof["fit"]["final"] == sha
        self.key = key
        groups = [replay(mode, model, key, root, phase) for mode, _, _ in ROLES]
        self.lanes, trials = zip(*groups)
        assert len({v["start"] for v in trials}) == 1
        self.outcomes = trials
        self.plan = [(int(np.ceil(k * .4)), w) for k, w in c.plan(EVENT, key)]
        self.steps = min(1000, int(np.ceil(.4 * max(v["stop"] for v in trials))))
        self.end = LEAD + self.steps
        self.split = self.end + 315
        self.total = self.split + 355
        self.beats = [(0, "intro"), (LEAD - 60, "tick"), (LEAD - 30, "tick"), (LEAD, "go")]
        self.beats += [(LEAD+i, w) for i, w in self.plan[1:] if i < self.steps]
        self.beats.append((self.end + 41, "end"))
        self.beats.append((self.split, "tick"))
        self.stills = [66, LEAD-30, LEAD+92, LEAD+min(self.steps, self.plan[1][0]+24),
                       LEAD+min(self.steps, self.plan[2][0]+12), LEAD+min(self.steps, self.plan[3][0]+21),
                       self.end, self.end + 193, self.split + 64, self.total-40]
        rows = ck.read(root/"summary.csv")
        self.scores = {a:mean(float(v["metres"]) for v in rows
                              if v["event"]=="changes" and v["arm"]==a)
                       for a in ("dark", "ppo", "coach", "copy", "label", "present")}
        self.nkeys = int(next(v["n"] for v in rows if v["event"] == "changes")) // 4
        self.earth = {a: mean(float(v["metres"]) for v in rows
                             if v["event"] == "earth" and v["arm"] == a) for a in ("coach", "dark")}
        self.recap = {}
        for a in ("coach", "ppo"):
            for s in p.PILOT:
                records = ck.read(root/f"{phase}-{s}-{a}"/"runs.csv")
                medley = [v for v in records if v["event"] == EVENT]
                assert [int(v["key"]) for v in medley] == list(r.KEYS)
                self.recap[f"{s}-{a}"] = [int(v["finish"]) for v in medley]
        self.finish = {a: sum(round(float(v["finish"])*int(v["n"])) for v in rows
                             if v["event"] == "changes" and v["arm"] == a)
                       for a in self.scores}
        self.evidence = dict(key=key, medley=self.recap, finishes=self.finish, event=EVENT, seed=SEED, graduate=sha,
                             control=c.SWITCH["sha256"], trials=list(trials),
                             changes=self.scores, earth=self.earth, selection="first scheduled student and evaluation start")
        self.cam = []
        cam = size = None
        # Let competitors run through the 40 m opening, then pan smoothly.
        for j in range(self.steps+1):
            on_track = [lane[0][j] for lane, info in zip(self.lanes, trials)
                        if info["finish"] or j < info["stop"]*.4+22]
            cam, size = race_camera(min(on_track), max(on_track), 48., .02, cam, size)
            self.cam.append((cam - 1100./size, size))

    def medley(self, im, frame):
        bar(im, 0, 119, 1920, 861, DARK)
        bar(im, 806, 0, 1114, 114, navy)
        title(im, 1850, 62, "MOON TO ICE    /    20-SECOND SURVIVAL", 33, gold, 1025, 1)
        title(im, 94, 216, "Does that happen on other starts?", 61, white, 1680)
        title(im, 96, 295, "Two practice seeds. Each column repeats the same start across four runners.",
              32, COLD, 1710, face="Bold")
        for i, k in enumerate(r.KEYS):
            title(im, 646 + i*63, 388, f"{k%100:02d}", 23, COLD, 50, .5, "Black")
        for i, (s, a) in enumerate((s, a) for s in p.PILOT for a in ("ppo", "coach")):
            y = 465 + (i//2)*225 + (i%2)*85
            tint = white if a == "ppo" else TINT[1]
            title(im, 93, y, str(s), 31, COLD, 111)
            title(im, 224, y, "PPO" if a == "ppo" else "PPO + self-teaching", 31, tint, 355)
            wins = self.recap[f"{s}-{a}"]
            for j, win in enumerate(wins):
                cx = 646 + j*63
                if frame < 2*j:
                    continue
                if win:
                    cv.circle(im, (cx, y), 17, MINT, -1, AA)
                else:
                    cv.line(im, (cx-11, y-11), (cx+11, y+11), ink("9aaac6"), 4, AA)
                    cv.line(im, (cx-11, y+11), (cx+11, y-11), ink("9aaac6"), 4, AA)
            if frame >= 32:
                title(im, 1795, y, f"{sum(wins)}/{len(wins)}", 39, tint, 181, 1)
        title(im, 94, 900, "Green dot    Survived 20 s                  Cross    Fell before time",
              29, MINT, 1560, face="Black")

    def results(self, im):
        # One preassigned race is an example. The panel refers to the full cohort.
        bar(im, 0, 119, 1920, 861, DARK)
        bar(im, 806, 0, 1114, 114, navy)
        title(im, 1850, 62, "ALL CHANGED EVENTS    /    BOTH PRACTICE SEEDS", 31, gold, 1025, 1)
        title(im, 93, 198, "Staying up and getting farther are different skills.", 61, white, 1650)
        title(im, 94, 270, f"{self.nkeys} starts   ×   4 events    /    Mean distance to a fall or the 20 s clock",
              31, COLD, 1630, face="Bold")
        title(im, 1791, 270, "SURVIVED", 24, COLD, 195, 1, "Black")
        ranks = (("dark", "Gauge switched off", TINT[0]), ("ppo", "PPO practice", white),
                 ("coach", "PPO + self-teaching", TINT[1]), ("copy", "Self-teaching only", TINT[1]),
                 ("label", "PPO + physics labels", MINT), ("present", "Live gauge", TINT[2]))
        for j, (k, name, tint) in enumerate(ranks):
            y = 361 + j*86
            title(im, 97, y, name, 36, tint, 433)
            bar(im, 560, y-13, 710, 26, ink("244069"))
            bar(im, 560, y-13, round(710*self.scores[k]/50), 26, tint)
            title(im, 1505, y, f"{self.scores[k]:.2f} m", 39, white, 206, 1)
            n = self.nkeys*4*(1 if k in c.NO_NOTICE else len(p.PILOT))
            title(im, 1791, y, f"{self.finish[k]}/{n}", 34, tint, 182, 1)
        title(im, 95, 897, "One Switch history   /   Two practice seeds per learned method   /   Development evidence",
              26, gold, 1660, face="Black")

    def frame(self, i):
        t = int(np.clip(i-LEAD, 0, self.steps))
        z, world = next((j, w) for j, w in reversed(self.plan) if t >= j)
        name = ("Earth", "Moon", "Ice")[world]
        if world == 0 and z:
            name = "Earth restored"
        detail = ("NORMAL PHYSICS", "25% GRAVITY", "5% FRICTION")[world]
        left, scale = self.cam[t]
        im = np.zeros((1080, 1920, 3), dtype=np.uint8)
        scene(im, world, left, scale, t/FPS, False)
        bar(im, 0, 0, 1920, 119, navy)
        bar(im, 0, 115, 1920, 5, gold)
        for j, tint in enumerate(TINT):
            slash(im, 27+j*32, 23, 54, 68, tint, 32)
        title(im, 160, 35, "THE IMPOSSIBLE OLYMPICS", 26, COLD, 570)
        title(im, 158, 81, "THE BLIND MEDLEY", 45, white, 612)
        title(im, 836, 37, "CURRENT PHYSICS", 22, COLD, 400, face="Black")
        title(im, 835, 82, name.upper(), 36, gold, 456)
        title(im, 1454, 68, detail, 28, white, 271, .5)
        digits(im, f"{t / FPS:05.2f}", 1870, 59, 51, white, navy, 1)
        if z and t-z < 16:
            cv.rectangle(im, (0, 118), (1919, 942), white, max(1, 10-int(.55*(t-z))), AA)

        for j, ((x, pose), row) in enumerate(zip(self.lanes, self.outcomes)):
            _, label, role = ROLES[j]
            base, color = BASES[j], TINT[j]
            root = (x[t] - left)*scale
            fallen = row["finish"] == 0 and t >= row["stop"]*.4
            point = pose[t] * [scale, -scale] + [-left*scale, base]
            if point[..., 0].max() >= 278:
                if fallen:
                    # No generated fall motion after the simulator has stopped.
                    age = t - row["stop"]*.4
                    alpha = max(.21, 1.0 - age/55.)
                    ghost = im.copy()
                    athlete(ghost, "walk", point, color, scale, base, root, row["stop"]/c.HERTZ)
                    cv.addWeighted(ghost, alpha, im, 1-alpha, 0, im)
                    if root > 329:
                        title(im, round(root), base-117, "OUT", 24, white, 87, .5)
                else:
                    athlete(im, "walk", point, color, scale, base, root, t/FPS)
            if not fallen and i >= LEAD:
                assert 273 < root < 1898, (i, j, root)
            slash(im, -45, base-143, 319, 130, navy, 22)
            bar(im, 0, base-143, 255, 5, color)
            title(im, 21, base-111, label, 32, color, 207)
            digits(im, f"{x[t]:.2f} m", 21, base-69, 34, white, navy)
            status = "Fall  •  frozen" if fallen else ("Finished" if t == 1000 else role)
            title(im, 22, base-34, status, 20, RED if fallen else COLD, 195, face="Black")
            if not fallen and i >= LEAD and t < self.steps:
                cx = round(root)
                cy = round(point[..., 1].min())-13
                poly(im, [(cx-9,cy-9), (cx+9,cy-9), (cx,cy+1)], color)

        if i < LEAD:
            shade = im.copy()
            slash(shade, 204, 151, 1512, 184, navy, 45)
            cv.addWeighted(shade, .96, im, .04, 0, im)
            title(im, 960, 212, "Can a runner feel the physics change?", 56, white, 1358, .5)
            title(im, 960, 282, "Same starting pose. Only the bottom runner has a physics gauge.",
                  32, gold, 1386, .5, "Bold")
            if i >= LEAD-90:
                for j in range(3):
                    cv.circle(im, (911+j*49, 369), 16, gold if i>=LEAD-90+30*j else DARK, -1, AA)
        elif t - z < 89 and z:
            message = ("Normal gravity and traction", "Gravity drops to one quarter", "Traction drops to five percent")[world]
            width = 850
            x = int(960-width/2-54*(1-ease((t-z+2)/11)))
            slash(im, x, 190, width, 77, navy, 19)
            title(im, x+width/2, 227, message, 39, gold, width-72, .5)
        bar(im, 0, 978, 1920, 102, navy)
        if i >= self.split:
            self.results(im)
            gain = self.scores["coach"] - self.scores["ppo"]
            earth = self.earth["coach"] - self.earth["dark"]
            bottom = f"Student vs PPO on changes   {gain:+.2f} m     /     Student vs original on Earth   {earth:+.2f} m"
        elif i > self.end + 35:
            self.medley(im, i - self.end - 36)
            totals = [sum(sum(self.recap[f"{s}-{a}"]) for s in p.PILOT) for a in ("coach","ppo")]
            bottom = f"Medley survival     Student  {totals[0]}/32      •      PPO  {totals[1]}/32      /      One teacher history"
        elif i < LEAD:
            bottom = "No warnings. The student learned from its earlier self with the gauge on."
        elif t == self.steps:
            n = sum(info["finish"] for info in self.outcomes)
            bottom = f"{n} of 3 survived 20 seconds. Now compare all the races."
        elif world == 0 and z == 0:
            bottom = "The student gets only body motion, a clock and its recent commands."
        elif world == 1:
            bottom = "Each athlete has to land under lower gravity."
        elif world == 2:
            bottom = "The student never practised switching directly from Moon to ice."
        else:
            bottom = "Watch the first two seconds after traction returns."
        title(im, 44, 1028, bottom, 32, white, 1420, face="Bold")
        title(im, 1865, 1013, "DEVELOPMENT", 19, gold, 305, 1, "Black")
        tag = f"SEED {SEED}  •  START {self.key}" if i <= self.end+35 else "9511  +  9512    •    16 STARTS"
        title(im, 1865, 1046, tag, 18, COLD, 353, 1, "Black")
        return im


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--release", action="store_true", help="Pack the preassigned classroom student")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="Use the optional timing-rival production utilities")
    ap.add_argument("--copy-from", type=Path)
    args = ap.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.release:
        release()
    film = BlindMedley()
    if args.verify:
        verify_film(film, args.folder)
        return
    args.folder.mkdir(parents=True, exist_ok=False)
    if args.gpu or args.copy_from:
        from rival import production
        if args.copy_from:
            production.compressed(film, args.copy_from, args.folder, args.gpu)
        else:
            production.make(film, args.folder, args.gpu, args.preview)
    else:
        output(film, args.folder, args.preview)
        if not args.preview:
            verify_film(film, args.folder)


if __name__ == "__main__":
    main()
