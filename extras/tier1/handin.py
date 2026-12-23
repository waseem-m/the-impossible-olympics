"""Make a lean course package from tracked files at a specific Git revision."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath
import argparse
import stat
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
TOP = "RobustRL"
FILES = {
    "METHODOLOGY.md", "extras/CREDITS.md", "extras/STORAGE.md", "extras/requirements.txt",
    "extras/tools/between.py", "extras/live/evidence/stadium27.json",
    "extras/run", "extras/live/run", "docs/rl-study/check_standard.py",
    "extras/standard/HISTORY.md", "extras/standard/LOCKED.md",
    "extras/standard/courses.json","extras/standard/AUDIT.md", "extras/standard/FAIRNESS.md",
    "extras/standard/PROTOCOL.md", "extras/standard/INFORMATION.md",
    "extras/memory/RESULTS.md", "extras/sprint80/DESIGN.md",
    "extras/teacher/SECOND_RESULT.md", "extras/rival/PROTOCOL.md",
    "extras/surprise/README.md", "extras/surprise/evidence/rotation/contrasts.csv",
    "finals/COURSE.md", "finals/README.md", "finals/CREDITS.md", "finals/REPRODUCE.md",
}
TREES = (
    "extras/vendor/", "extras/live/models/", "extras/stadium/",
    "extras/live/roster/", "extras/live/specialists/", "extras/live/reference/",
    "extras/live/legs/", "extras/live/partner/","extras/live/runners/",
    "extras/sprint80/weights/", "extras/clinic/evidence/budget/",
    "extras/teacher/evidence/second-chance/", "extras/standard/evidence/tables/",
    "docs/rl-study/exam/", "finals/generated/tables/", "extras/tier1/",
)


def selected(name):
    p = PurePosixPath(name)
    if name.startswith("extras/tier1/films/") or name.endswith(".mp4"):
        return False
    if name in {"extras/tier1/rehearse.py", "extras/tier1/lab.py", "extras/tier1/figures.py"}:
        return False  # Editorial tools depend on the separate teaching edition.
    if name.startswith("extras/tier1/submission/"):
        return False
    if name in FILES or name.startswith(TREES):
        return True
    if p.suffix == ".py" and p.parts[0] == "extras":
        return p.parent.as_posix() in {"extras","extras/live","extras/academy","extras/clinic",
            "extras/sprint80","extras/teacher","extras/core","extras/arena_runtime","extras/memory","extras/standard"}
    return False


def index(ref, draft):
    # Draft mode is for an isolated packaging check, never the final ZIP.
    if draft:
        names = subprocess.check_output(["git","ls-files","-z","--cached","--others","--exclude-standard"],cwd=ROOT)
        for raw in sorted(set(names.split(b"\0"))):
            name = raw.decode()
            if name and selected(name):
                p = ROOT/name
                assert p.is_file() and not p.is_symlink()
                yield name, p.stat().st_mode, p.read_bytes()
        return
    listing = subprocess.check_output(["git","ls-tree","-rz",ref],cwd=ROOT)
    with subprocess.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=-1,stdout=-1) as pipe:
        for line in listing.split(b"\0"):
            if not line:
                continue
            info, path = line.split(b"\t")
            name = path.decode()
            if not selected(name):
                continue
            mode, kind, oid = info.split()
            assert kind == b"blob" and mode in (b"100644",b"100755")
            pipe.stdin.write(oid+b"\n")
            pipe.stdin.flush()
            key, t, size = pipe.stdout.readline().split()
            assert key == oid and t == kind
            data = pipe.stdout.read(int(size))
            assert len(data)==int(size) and pipe.stdout.read(1)==b"\n"
            yield name, int(mode,8), data
        pipe.stdin.close()
        assert pipe.wait()==0


def package(path, report=None, draft=False, revision="HEAD"):
    if not draft and not report:
        raise ValueError("Provide the course PDF.")
    if path.exists():
        raise FileExistsError(path)
    ref = subprocess.check_output(["git","rev-parse","--verify",revision+"^{commit}"],cwd=ROOT,text=True).strip()
    t = int(subprocess.check_output(["git","show","-s","--format=%ct",ref],cwd=ROOT))
    clock = datetime.fromtimestamp(t,timezone.utc).timetuple()[:6]
    digests = {}
    with zipfile.ZipFile(path,"x") as target:
        def add(name, data, mode=0o644):
            assert name not in digests and ".." not in PurePosixPath(name).parts
            assert not Path(name).is_absolute() and "\\" not in name
            archive = zipfile.ZipInfo(TOP+"/"+name,clock)
            archive.create_system = 3
            archive.external_attr = ((0o755 if mode&0o111 else 0o644)|stat.S_IFREG) << 16
            target.writestr(archive,data,zipfile.ZIP_DEFLATED,compresslevel=6)
            digests[name] = sha256(data).hexdigest()
        for name,mode,data in index(ref,draft):
            if name == "extras/tier1/COURSE.md":
                add("README.md",data)
            add(name,data,mode)
        if report:
            assert report.read_bytes().startswith(b"%PDF")
            add("Report.pdf",report.read_bytes())
        add("SOURCE.txt",(("Draft. Uncommitted files for packaging checks only.\n" if draft else "")+
              "https://github.com/waseem-m/the-impossible-olympics/tree/"+ref+"\n").encode())
        if not draft:
            assert {"README.md","Report.pdf","extras/tier1/evidence/tables/results.json",
                    "extras/tier1/play","extras/tier1/evidence/scores/digest.json"} <= digests.keys()
        add("SHA256SUMS","".join(f"{digests[k]}  {k}\n" for k in sorted(digests)).encode())
    with zipfile.ZipFile(path) as verify:
        for name, fingerprint in digests.items():
            assert fingerprint==sha256(verify.read(TOP+"/"+name)).hexdigest()
        assert len(verify.namelist())==len(digests)
    print(len(digests),"files",ref,sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--report",type=Path)
    p.add_argument("--revision",default="HEAD")
    p.add_argument("--draft",action="store_true")
    a = p.parse_args()
    package(a.output,a.report,a.draft,a.revision)
