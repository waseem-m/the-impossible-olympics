"""Verified first-block exhibition films. Every heat is simulated twice."""
from pathlib import Path
import argparse
import json
from subprocess import PIPE, run, Popen, check_output
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from scipy.io import wavfile
from recording import sound
from tier1.meet import Meet, ticket, ROLES
from tier1.stadium import (Director, name, subtitle, chip, title, white, gold, MINT, colors, navy,
                            ASK, EXPLAIN, fill, COLD, STEEL, HUSH, lower, strip, backdrop)
from tier1.readout import HOME, unpack, summarize
from tier1.common import sha, save

FPS = 50
# All movies use the first registered block in each sport and start 69,000,001.
PROGRAM = {
    "comeback": ("cat", "teacher", "ordinary"),
    "cat-field": ("cat", "jump", "both"),
    "biped-field": ("biped", "jump", "both"),
    "pick-a-bar": ("cat", "jump", "opponent"),
    "spring-rival": ("biped", "jump", "opponent"),
    "cat-medley": ("cat", "schools", "moon_ice"),
    "biped-medley": ("biped", "schools", "moon_ice"),
    "cat-clock": ("cat", "timing", "attack_to_ice"),
    "biped-clock": ("biped", "timing", "attack_to_ice"),
}
FINAL = dict(teacher="An earlier policy can teach a lost skill. Rollback costs no training.",
             schools="The average includes every fall and all five changing races.",
             timing="Compare random and rival practice on races without an opponent.",
             jump="Ordinary courses test what carries over after the rival leaves.")


def visible_table(t):
    study, arms = ROLES[t.game]
    packed = unpack(HOME/"scores", t.body+"-"+study)
    data = packed["records"]
    output = []
    for a in arms:
        reports = [r for r in data if r["arm"] == a and r.get("kind", "final") == "final"]
        rows = [q for r in reports for q in r["rows"] if
                (q["event"] in ("to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")
                 if t.running else q["panel"] == "ordinary")]
        assert len(rows) == 96*len(reports)*(5 if t.running else 1)
        x = summarize(rows, t.running)
        if t.running:
            detail = f'{len(reports)} blocks, 96 starts each'
            score = f'{x["metres"]:.2f} m'
        else:
            detail = f'{x["finishes"]:,} finishes in {len(rows):,} races'
            score = f'{x["legal"]:.1%}'
        output.append((name(t, a), score, detail))
    if t.game == "teacher":
        note = "One career. Four continuations per method. Early raced once per start."
    elif t.game == "jump":
        note = "One parent. Three paired continuations per method. Each faced 96 starts."
    elif t.game == "timing":
        note = "Matched continuations of the same selected parents. No rival in this test."
    else:
        note = "Three paired training seeds. Each start uses the same physics schedule across lanes."
    return output, note


def freeze(race):
    r = race.certify()
    x = race.ticket
    q = dict(athletes=[], method="Independent re-run compared at every motor boundary on the track or every judged substep over hurdles",
             recorded=r, evidence=visible_table(x), selection="First declared training block and first exhibition key.")
    for u in race.lanes:
        z = dict(label=name(x, u.file.name), origin=u.start,
                 samples=u.stop+1, step_ms=u.dt)
        if x.running:
            z["changes_ms"] = [(int(i+1)*u.period, int(u.tape[i+1])) for i in
                               np.flatnonzero(np.diff(u.tape)) if (i+1)*u.skip <= u.stop]
            z["clock"] = u.switch
        else:
            z.update(layout=u.plan,
                     contacts=[(int(i), int(tick)*u.dt) for i, tick in u.engine.contacts
                               if tick <= u.stop])
        q["athletes"].append(z)
    return q


def highlight(r):
    """Choose a close view within this fixed example, never an alternative start."""
    t = r.ticket
    if t.running:
        starts = [(a.switch, i) for i, a in enumerate(r.lanes) if a.switch is not None]
        if starts:
            x, i = min(starts)
        else:
            i = 2
            changes = np.flatnonzero(np.diff(r.lanes[i].tape))
            x = (int(changes[0])+1)*r.lanes[i].period if len(changes) else 5000
        if all(a.stop*a.dt < x for a in r.lanes):
            x = max(a.stop*a.dt for a in r.lanes)
            i = int(np.argmax([a.stop for a in r.lanes]))
        return i, x
    hits = [(int(row["hit"])*e.dt, i) for i, e in enumerate(r.lanes)
            for row in e.tr.detail if row["hit"] >= 0]
    if hits:
        ms, i = min(hits)
    else:
        i = (r.result() or [0])[0]
        e = r.lanes[i]
        j = int(np.argmax([h for _, h in e.plan]))
        ms = int(np.argmin(abs(e.q[:e.stop+1, 0]-e.origin-e.plan[j][0])))*e.dt
    return i, ms


class Movie:
    def __init__(self, title_id):
        self.name = title_id
        t = self.t = ticket(*PROGRAM[title_id])
        self.race = r = Meet(t)
        r.advance(t.end)
        self.art = Director(r)
        self.data = freeze(r)
        if t.game=="schools" and t.body=="biped":
            # Report actual exposure on these five races. The registered result
            # still includes every scheduled start, including pre-change falls.
            scores=unpack(HOME/"scores","biped-running")["records"]
            panel=[q for rec in scores if rec["arm"] in ("T1","T5","T6")
                   and rec["kind"]=="final" for q in rec["rows"] if q["onset"]>=0
                   and q["event"] in ("to_moon","to_ice","to_leg","moon_ice","ice_moon")]
            assert len(panel)==4320
            self.data["coverage"]=[sum(r[k] for r in panel) for k in ("reached","restored","survive")]+[len(panel)]
        self.focus, ms = highlight(r)
        self.back = max(0, min(r.end-1600, ms-1060))
        self.go = 165
        self.bell = self.go+(r.end+19)//20
        self.slow = self.bell+118
        self.board = self.slow+min(320, (r.end-self.back)//5+1)
        self.total = self.board+288
        self.data.update(replay=dict(focus=self.focus, starts_ms=self.back, rate=.25),
                         edit=dict(go=self.go, bell=self.bell, replay=self.slow, board=self.board))
        self.beats = [(0, "intro"), (65, "tick"), (116, "tick"), (self.go, "go"),
                      (self.bell, "end"), (self.board, "intro")]
        cues = []
        for artist in self.data["athletes"]:
            cues += artist.get("changes_ms", [])
        for ms, c in sorted(set(cues)):
            self.beats.append((self.go+ms//20, c))
        self.stills = [33, self.go+min(128, (self.bell-self.go)//2),
                       self.go+min(430, (self.bell-self.go)*2//3),
                       self.bell+60, self.slow+(self.board-self.slow)*2//3, self.board+125]
        if self.name == "biped-medley":
            self.stills[2]=self.go+845

    def stats(self, i):
        t = self.t
        im = backdrop(4 if t.running else 0)
        strip(im, t, "STUDY", clock=False)
        fill(im, 0, 279, 1920, 710, HUSH)
        heading = ("Mean distance across five changing races" if t.running else
                   "Legal finishes on familiar courses")
        title(im, heading, 66, 357, 60, white, face="BlackItalic", width=1755)
        records, notes = self.data["evidence"]
        for j, (who, value, detail) in enumerate(records):
            y = 500+132*j
            c = colors[j]
            fill(im, 67, y-52, 9, 104, c)
            title(im, who, 112, y, 49, c, face="BlackItalic")
            title(im, value, 1027, y, 70, white, 1.)
            title(im, detail, 1132, y, 30, COLD, width=685)
        title(im, notes, 69, 908, 33, MINT, face="Bold", width=1783)
        lower(im, FINAL[t.game], "Full comparison", gold)
        return im

    def fall_timeline(self, ms):
        """Show a stopped Biped heat without making an inactive lane appear to respond."""
        t=self.t
        pack=self.race.lanes
        im=backdrop(0)
        strip(im,t,"RACE",ms)
        fill(im,0,130,1920,864,HUSH)
        title(im,"Why did the distances stop changing?",65,225,59,white,face="BlackItalic")
        title(im,"All three runners fell. The score keeps their last position through 20 seconds.",67,303,36,COLD)
        lane=pack[0]
        timeline=lane.tape
        # One prescribed schedule, one horizontal scale. The bars end at actual
        # physical stopping times. Later planned law changes have no effect.
        assert all(np.array_equal(z.tape,timeline) for z in pack)
        edge=[0,*[(k+1)*lane.period for k in np.flatnonzero(np.diff(timeline))],t.end]
        pos=lambda x: 402+round(1400*x/t.end)
        for a,b in zip(edge,edge[1:]):
            w=int(timeline[a//lane.period])
            fill(im,pos(a),382,pos(b)-pos(a)-2,65,[STEEL,(105,63,97),(140,99,9),navy][w])
            title(im,("Earth","Moon","Ice","Weak leg")[w],(pos(a)+pos(b))//2,425,30,white,.5)
        for sec in (0,5,10,15,20):
            x=pos(1000*sec)
            title(im,f"{sec} s",x,497,28,COLD,.5)
            cv.line(im,(x,520),(x,906),STEEL,2)
        title(im,"Scheduled law",62,425,32,gold)
        for i,z in enumerate(pack):
            y=584+125*i
            stop=z.stop*z.dt
            assert stop<=ms
            end=pos(stop)
            title(im,name(t,z.file.name),62,y+12,39,colors[i],width=309)
            fill(im,402,y-14,end-402,28,colors[i])
            cv.circle(im,(end,y),23,colors[i],-1,cv.LINE_AA)
            x=min(end+51,1360)
            title(im,f"Fall at {stop/1000:.3f} s",x,y-8,31,white)
            title(im,f"{z.pos(stop):.2f} metres",x,y+34,28,COLD)
        cursor=pos(ms)
        cv.line(im,(cursor,367),(cursor,383),gold,6,cv.LINE_AA)
        cv.line(im,(cursor,449),(cursor,463),gold,6,cv.LINE_AA)
        cv.line(im,(402,921),(cursor,921),gold,5,cv.LINE_AA)
        title(im,"Elapsed time",1805,964,28,gold,1.)
        if ms >= edge[-2] and max(a.stop*a.dt for a in pack)<10000:
            reached, restored, survived, total = self.data["coverage"]
            fill(im,1260,520,587,372,navy)
            title(im,"ALL FIVE CHANGING EVENTS",1290,579,29,MINT)
            title(im,f"{total:,} Biped trials",1290,656,54,white)
            for i,(value,word) in enumerate(((reached,"felt the change"),(restored,"ran after restoration"),
                                              (survived,"reached the finish"))):
                title(im,str(value),1370,718+57*i,38,gold,1.)
                title(im,word,1398,718+57*i,31,white)
        lower(im,"A runner must still be upright at a change for that law to affect it.","Time to the fall",gold)
        return im

    def frame(self, i):
        t, race = self.t, self.race
        if i < self.go:
            im = self.art.frame(0, "GET READY", tags=False, caption=(ASK[t.game], "Pick a lane"))
            chip(im, str(3-i//55), 841, 159, 93, gold, navy, 238)
            for j, role in enumerate(ROLES[t.game][1]):
                msg = EXPLAIN.get(role, "Selected parent")
                chip(im, msg, 606, 447+j*182, 30, navy, colors[j], 775)
            return im
        if i < self.bell:
            ms = (i-self.go)*20
            if (t.game=="schools" and t.body=="biped" and
                    ms >= max(z.stop*z.dt for z in race.lanes)+1600):
                return self.fall_timeline(ms)
            line, subject = self.comment(ms)
            return self.art.frame(ms, "RACE", caption=(line, subject))
        if i < self.slow:
            return self.art.score(caption=("Now watch the same race in slow motion.", "One start"))
        if i < self.board:
            ms = self.back+5*(i-self.slow)
            line = ("Watch the runner as conditions change." if t.running else
                    "The judge checks the whole body, including the trailing foot.")
            if t.running and race.lanes[self.focus].finished(ms):
                line = "After a fall the distance stays fixed."
            return self.art.frame(ms, "REPLAY    ¼×", focus=self.focus,
                                  caption=(line, "Same start"))
        return self.stats(i)

    def comment(self, ms):
        t = self.t
        if t.running:
            if all(a.finished(ms) for a in self.race.lanes):
                return ("All runners have fallen. Their last distances stand until the bell.", "Distance rule")
            if t.attack:
                return ("One rival reads each lane separately. Only the onset can change.", "Seven seconds")
            if ms < 3000:
                return ("How far can each athlete go in 20 seconds?", "Shared scale")
            if ms > 16200:
                return ("A fall stops a Biped. A tumbling Cat can keep earning distance.", "Distance rule")
            return ("The runner can sense the current law. It gets no warning.", "Watch the switch")
        if t.attack:
            return ("The rival chooses an order after seeing the approach. All six orders are legal.", "Same set of bars")
        if t.game == "teacher":
            if ms < 7900:
                return ("Each Cat sees the next distance. Its height sensor always reads 26 cm.", "Limited vision")
            if ms < 14700:
                return ("The trainee in lane three learned from lane one before this race.", "Earlier teacher")
            return ("A hit rules out a win, even for a faster Cat.", "Seven clean jumps")
        return ("The same start, different training. No rival intervenes during this exam.", "Height in cm")


def probe(target, frames):
    data = json.loads(check_output(["ffprobe", "-v", "error", "-of", "json",
                      "-show_streams", str(target)]))
    v, a = data["streams"]
    assert v["codec_name"] == "h264" and a["codec_name"] == "aac"
    assert v["avg_frame_rate"] == "50/1" and int(v["nb_frames"]) == frames
    assert abs(float(a["duration"])-frames/50) < .05
    run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-i",
         str(target), "-map", "0", "-f", "null", "-"], check=True)
    return [v["width"], v["height"]]


def encode(movie, folder, codec="auto"):
    name = movie.name
    folder.mkdir(parents=True, exist_ok=True)
    fp = folder/(name+".mp4")
    if fp.exists():
        raise FileExistsError(fp)
    with TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        audio = temp/"sound.wav"
        wavfile.write(audio, 48000, sound(movie.beats, movie.total))
        for encoder in (["nvenc", "cpu"] if codec == "auto" else [codec]):
            partial = temp/(encoder+".mp4")
            opts = (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18",
                     "-b:v", "0", "-spatial_aq", "1"] if encoder == "nvenc" else
                    ["-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "17"])
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "50",
                   "-i", "pipe:0", "-i", str(audio), "-map", "0:v", "-map", "1:a", *opts,
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                   "-metadata", "title=The Impossible Olympics / "+movie_title(movie), str(partial)]
            p = Popen(cmd, stdin=PIPE)
            try:
                with p.stdin:
                    for index in range(movie.total):
                        im = movie.frame(index)
                        assert im.shape == (1080, 1920, 3) and im.dtype == np.uint8
                        p.stdin.write(memoryview(np.ascontiguousarray(im)))
            except BrokenPipeError:
                pass
            finally:
                code = p.wait()
            if not code:
                assert probe(partial, movie.total) == [1920, 1080]
                partial.replace(fp)
                break
            print("Encoder unavailable", encoder, code, flush=True)
        else:
            raise RuntimeError("No working H.264 encoder")
    save(fp.with_suffix(".json"), dict(frames=movie.total, beats=movie.beats, fps=FPS, encoder=encoder,
                                       sha256=sha(fp), data=movie.data))
    print(fp.name, movie.total, encoder, sha(fp)[:12], flush=True)


def movie_title(movie):
    return subtitle(movie.t)+" "+movie.name.replace("-", " ").title()


def contact(movie, folder):
    folder.mkdir(exist_ok=True, parents=True)
    frames = [cv.resize(movie.frame(i), (640, 360), interpolation=cv.INTER_AREA) for i in movie.stills]
    image = np.vstack([np.hstack(frames[k:k+2]) for k in range(0, 6, 2)])
    assert cv.imwrite(str(folder/(movie.name+".jpg")), image, [cv.IMWRITE_JPEG_QUALITY, 94])


def confirm(movie, folder):
    src = folder/(movie.name+".mp4")
    r = json.loads(src.with_suffix(".json").read_text())
    assert sha(src) == r["sha256"] and r["frames"] == movie.total
    assert r["data"] == json.loads(json.dumps(movie.data))
    # The pinned display build can omit OpenCV video I/O. Decode using
    # system ffmpeg, exact frame indices and one sequential pass instead.
    selector = "+".join("eq(n,"+str(n)+")" for n in movie.stills)
    frames = check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                           "-i", str(src), "-vf", "select='"+selector+"'", "-fps_mode", "passthrough",
                           "-an", "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"])
    images = np.frombuffer(frames, dtype=np.uint8).reshape(len(movie.stills), 1080, 1920, 3)
    scores = [cv.PSNR(frame, movie.frame(n)) for n, frame in zip(movie.stills, images, strict=True)]
    assert min(scores) > 25, scores
    print(src.stem, "exact frames", len(scores), "minimum PSNR", round(min(scores), 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--codec", choices=("auto", "nvenc", "cpu"), default="auto")
    p.add_argument("names", nargs="+", choices=PROGRAM)
    a = p.parse_args()
    for key in a.names:
        m = Movie(key)
        if a.preview:
            contact(m, a.folder)
        elif a.verify:
            confirm(m, a.folder)
        else:
            encode(m, a.folder, a.codec)
            confirm(m, a.folder)
