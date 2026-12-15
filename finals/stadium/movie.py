"""50 Hz edit and deterministic stereo stadium mix. No ML libraries or simulator used."""

from broadcast import *
from lens import pair_frames
import sys, subprocess as sp, time
from scipy import signal
from scipy.io import wavfile

files = ["qualifier", "moon", "butter", "sleepy", "medley", "reverse", "ghost", "physics", "growth", "swap", "methods"]


def timeline(key):
    if key=="methods":
        from algocast import Methods
        h=Methods()
        for j in range(225,0,-1):
            yield h,0,j,0
        for t in range(0,1280,2):
            yield h,t,0,0
        for j in range(1,191):
            yield h,1280,0,j
        return
    if key=="growth":
        for chapter in range(4):
            h=Heat(key,chapter)
            if chapter==0:
                for j in range(225,0,-1):
                    yield h,0,j,0
            for t in range(0,600 if chapter<3 else 1280,2):
                yield h,t,0,0
        for j in range(1,201):
            yield h,1280,0,j
        return
    if key=="swap":
        for name in ("swap1","swap2"):
            h=Heat(name)
            for j in range(225,0,-1):
                yield h,0,j,0
            for t in range(0,1280,2):
                yield h,t,0,0
            for j in range(1,221):
                yield h,1280,0,j
        return
    if key == "physics":
        for k in (1, 2, 3):
            yield from pair_frames(k)
        return
    h = Heat(key)
    for j in range(225, 0, -1):
        yield h, 0, j, 0
    for t in range(0, 1280, 2):
        yield h, t, 0, 0
    hold = 285 if key in ("4","5") else 200 if h.ghost else 150
    for j in range(1, hold + 1):
        yield h, 1280, 0, j
    if key in ("1", "2", "3"):
        yield from pair_frames(int(key), slow=True)
    if h.race and h.record["close"]:
        replay = Heat(key, replay=True)
        for t in range(1080, 1280):
            yield replay, t, 0, 0
        for j in range(1, 126):
            yield replay, 1280, 0, j


def mixdown(frames, out):
    rate = 48000
    unit = rate // 50
    n = len(frames) * unit
    rng = np.random.default_rng(9001)

    def noise(n, lo, hi):
        a = signal.sosfilt(
            signal.butter(3, [lo, hi], btype="bandpass", fs=rate, output="sos"), rng.normal(size=n)
        )
        return a / (a.std() + 1e-6)

    audio = np.stack([noise(n, 200, 2600) for _ in range(2)], 1) * 0.021
    envelope = np.ones(n)

    def note(frame, f, d, v, pan=0, end=None, hiss=False):
        a = frame * unit
        m = min(n - a, round(rate * d))
        if m <= 0:
            return
        t = np.arange(m) / rate
        tail = np.exp(-4.2 * t / d) * np.minimum(1, t * 220) * np.minimum(1, (d - t) * 80)
        if hiss:
            wave = noise(m, f, end)
        else:
            wave = np.sin(2 * np.pi * (f * t + ((end or f) - f) * t * t / (2 * d)))
        audio[a : a + m] += ((wave * tail * v)[:, None]) * [1 - pan, 1 + pan]

    for i, (h, t, start, end) in enumerate(frames):
        if start == 225 or (t == 0 and not start and h.chapter):
            for j, f in enumerate([392, 587, 784]):
                note(i + 5 * j, f, 0.6, 0.11)
                note(i + 5 * j, f / 4, 0.65, 0.12)
        if start in (75, 50, 25):
            note(i, 659, 0.32, 0.18)
        if not start and t == 0:
            note(i, 1318, 0.63, 0.14)
            note(i, 100, 0.48, 0.21, end=45)
        if start or end > 1:
            continue
        if t in h.changes or (not h.replay and t-1 in h.changes) or end == 1:
            u = np.arange(min(n - i * unit, rate * 2)) / rate
            envelope[i * unit : i * unit + len(u)] += 1.45 * np.sin(np.pi * u / 2) * np.exp(-u * 0.8)
            if not end:
                k = h.worlds[t]
                note(i, 195, 0.85, 0.27, end=46)
                note(i, 430, 0.6, 0.08, 0, 6300, True)
                note(i, [494, 523, 988, 160, 1175][k], 1.2, 0.13, end=[740, 1046, 330, 55, 1568][k])
                if k == 3:
                    for j in [0, 7, 11, 19]:
                        note(i + j, 900, 0.09, 0.09, 0, 8700, True)
            else:
                for j, f in enumerate([392, 494, 587, 784]):
                    note(i + j * 5, f, 1, 0.1)
                    note(i + j * 5, f / 2, 0.8, 0.1)
        if end:
            continue
        for j in h.actors:
            hits = h.data["hits"][j]
            for step in [t] if h.replay else [t, t + 1]:
                if step > 0 and (np.isfinite(hits[step]) & np.isnan(hits[step - 1])).any():
                    pan = np.clip((h.dist[j, t] - h.cam[t]) * h.scale[t] / 1450, -0.7, 0.7)
                    note(i, 120 + 15 * j, 0.11, 0.055, pan, 43)
                    note(i, 450, 0.09, 0.019, pan, 2500, True)
    audio *= np.minimum(1.55, envelope)[:, None]
    audio[:9600] *= np.linspace(0, 1, 9600)[:, None]
    audio[-24000:] *= np.linspace(1, 0, 24000)[:, None]
    wavfile.write(out, rate, (np.tanh(audio * 1.45) * 32000).astype("int16"))


def make(idx):
    label = files[idx]
    key = str(idx) if idx < 6 else label
    path = Path("video/" + label + ".mp4")
    if path.exists():
        raise FileExistsError(path)
    seq = list(timeline(key))
    wav = "cache/" + label + ".wav"
    mixdown(seq, wav)
    started = time.monotonic()
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        "50",
        "-i",
        "pipe:0",
        "-i",
        wav,
        "-filter_threads",
        "1",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "cache/" + label + ".mp4",
    ]
    prev = None
    with sp.Popen(args, stdin=sp.PIPE) as enc:
        for j, (h, t, start, end) in enumerate(seq):
            # Held title cards and results can reuse the exact same scene.
            k = (
                h,
                t,
                start if start > 209 else (100 if start > 75 else start),
                min(160 if getattr(h, "key", None) in ("4","5") else 44, end),
            )
            if prev != k:
                im = h.frame(t, start, end)
            prev = k
            enc.stdin.write(memoryview(im))
            if not j % 200:
                print(label, j, round(time.monotonic() - started, 2), flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(label)
    Path("cache/" + label + ".mp4").rename(path)
    Path(wav).unlink()
    print(label, "complete", len(seq), time.monotonic() - started)


if __name__ == "__main__":
    make(int(sys.argv[1]))
