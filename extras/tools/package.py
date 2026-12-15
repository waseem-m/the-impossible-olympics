"""Create portable offline and full research archives. Run from the extras tree."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED


ROOT = Path(__file__).resolve().parents[1]
OMIT = {".git", ".venv", ".mpl", ".report-deps", ".pytest_cache", "__pycache__",
        "tmp", "release", "logs", "node_modules", ".DS_Store"}
PUBLIC = {"analysis", "comparison", "ledger", "height_grid", "learning", "checks"}
STORE = {".npz", ".zip", ".mp4", ".jpg", ".png", ".pdf", ".woff2"}
PREFIX = "extras/"
LIST = "CONTENTS.sha256"


def digest(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1024*1024), b""):
        h.update(block)
    return h.hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return digest(stream)


def include(path, full, art):
    rel = path.relative_to(ROOT)
    if OMIT.intersection(rel.parts) or path.suffix in {".pyc", ".pyo", ".tmp", ".bundle"}:
        return False
    if rel.parts[0].startswith(".") and rel.parts[0] != ".gitignore":
        return False
    if rel.name == LIST or not path.is_file():
        return False
    if full:
        return True
    if rel.parts[:2] == ("films","stills"):
        return rel.as_posix() in art
    if rel.parts[0] == "results":
        explicit=rel.parts[:3] in (("results","selection","shortlist"),
                                    ("results","selection","reversal"),
                                    ("results","selection","pool"))
        return ((rel.parts[1] in PUBLIC or explicit) and
                path.suffix in {".csv", ".json", ".md", ".txt", ".sha256"})
    return True


def walk(root):
    for item in sorted(root.iterdir()):
        if item.name in OMIT:
            continue
        if item.is_symlink():
            raise RuntimeError(f"Cannot bundle a link: {item}")
        if item.is_dir():
            yield from walk(item)
        else:
            yield item


def meta(name, executable=False):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or "\\" in name or "\n" in name:
        raise ValueError(name)
    entry = ZipInfo(PREFIX+name, date_time=(2000,1,1,0,0,0))
    entry.create_system = 3
    entry.external_attr = ((0o755 if executable else 0o644) | stat.S_IFREG) << 16
    entry.compress_type = ZIP_STORED if rel.suffix in STORE else ZIP_DEFLATED
    return entry


def add_archive(target, full, paths):
    digests = []
    with ZipFile(target, "x", allowZip64=True) as archive:
        for path in paths:
            name = path.relative_to(ROOT).as_posix()
            entry = meta(name, bool(path.stat().st_mode & 0o111))
            h = sha256()
            with path.open("rb") as src, archive.open(entry, "w",
                                force_zip64=path.stat().st_size>=2**31) as dest:
                for chunk in iter(lambda: src.read(1024*1024), b""):
                    dest.write(chunk)
                    h.update(chunk)
            digests.append(f"{h.hexdigest()}  {name}\n")
        if not full and not (ROOT/"tests/fixtures").exists():
            # A classroom copy omits the training directory. Keep the same
            # early regression inputs as the standalone source checkout.
            from source_edition import fixtures
            with TemporaryDirectory() as temporary:
                staging = Path(temporary)
                fixtures(staging/"tests"/"fixtures")
                for path in walk(staging):
                    name=path.relative_to(staging).as_posix()
                    archive.writestr(meta(name),path.read_bytes())
                    digests.append(f"{sha(path)}  {name}\n")
        archive.writestr(meta(LIST),"".join(digests).encode("utf8"))
    print("Wrote", target, len(digests), "files", round(target.stat().st_size/1e6,2), "MB", flush=True)
    check_zip(target,full)


def check_zip(target, full=None):
    with ZipFile(target) as archive:
        lines = archive.read(PREFIX+LIST).decode("utf8").splitlines()
        index = {PREFIX+name:h for h,name in (item.split("  ",1) for item in lines)}
        if len(index)!=len(lines) or len(index)+1!=len(archive.namelist()) or (
                set(index)|{PREFIX+LIST})!=set(archive.namelist()):
            raise ValueError("Undeclared, repeated or missing member")
        for name,h in index.items():
            rel = name.removeprefix(PREFIX)
            meta(rel)
            if OMIT.intersection(PurePosixPath(rel).parts):
                raise ValueError(name)
            if rel in {"play", "run", "live/run"} and not (
                    archive.getinfo(name).external_attr >> 16 & 0o111):
                raise ValueError(f"Missing executable flag on {rel}")
            with archive.open(name) as src:
                if digest(src)!=h:
                    raise ValueError(f"Corruption in {rel}")
        if full is not None:
            present = any(name.startswith(PREFIX+"results/") and name.endswith(".pt")
                          for name in index)
            if full!=present:
                raise ValueError("Incorrect treatment of training data")
        print("Verified",len(lines),"member hashes", flush=True)


def build(folder, dry=False, classroom=False):
    raw = (ROOT/"player/programme.js").read_text().strip()
    films = json.loads(raw.removeprefix("window.PROGRAMME=").removesuffix(";"))
    art = {f["art"] for f in films}
    paths = list(walk(ROOT))
    sets = {full:[p for p in paths if include(p,full,art)]
            for full in ([False] if classroom else [False,True])}
    if dry:
        for full, group in sets.items():
            print("Research" if full else "Classroom", len(group),
                  "files,",round(sum(p.stat().st_size for p in group)/1e6,2),"MB before compression")
        return
    from links import verify
    verify()
    if not folder.is_relative_to(ROOT/"release") and folder.is_relative_to(ROOT):
        raise ValueError("Use the ignored release folder or an external folder")
    if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT).strip():
        raise ValueError("Commit the final source snapshot before packaging")
    folder.mkdir(parents=True, exist_ok=False)
    files=[]
    for full,group in sets.items():
        label="Research" if full else "Classroom"
        f=folder/f"Extras_{label}.zip"
        add_archive(f,full,group)
        files.append(f)
    if not classroom:
        history=folder/"Extras_History.bundle"
        subprocess.run(["git","bundle","create",str(history),"--all"],cwd=ROOT,check=True)
        subprocess.run(["git","bundle","verify",str(history)],cwd=ROOT,check=True)
        files.append(history)
    (folder/"SHA256SUMS").write_text("".join(f"{sha(f)}  {f.name}\n" for f in files))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"release"/"specialists")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--classroom-only",action="store_true")
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    if args.check:
        check_zip(args.check)
    else:
        build(args.out.resolve(),args.dry_run,args.classroom_only)

