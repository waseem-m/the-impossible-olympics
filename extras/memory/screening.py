"""Small GitHub copy. Preserve every frame time and copy the original audio."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audio(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "copy", "-f", "adts", "-"]
    return sha256(subprocess.check_output(cmd)).hexdigest()


def copy(master, folder):
    name = master.stem
    spec = master.with_suffix(".json")
    info = json.loads(spec.read_text())
    assert info["name"] == name and info["sha256"] == digest(master) and info["fps"] == 50
    folder.mkdir(parents=True, exist_ok=True)
    movie = folder / master.name
    receipt = folder / f"{name}-copy.json"
    assert not any(p.exists() for p in [movie, receipt, folder / spec.name])
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / master.name
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-threads", "2", "-i", master,
                        "-filter_threads", "1", "-vf", "scale=1280:720:flags=lanczos",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-threads", "2",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", path], check=True)
        count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", path])
        assert int(count) == info["frames"]
        assert audio(path) == audio(master)
        data = dict(master_sha256=info["sha256"], copy_sha256=digest(path), audio_sha256=audio(path),
                    frames=int(count), seconds=int(count) / 50, bytes=path.stat().st_size)
        path.rename(movie)
    (folder / spec.name).write_bytes(spec.read_bytes())
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(name, data)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("master", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    copy(a.master, a.folder)
