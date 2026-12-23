"""Export the classroom show with its local media, notes, evidence and grading ZIP.

Use the checked-in screening copies or supply a verified directory of masters.
Existing files are accepted only when identical. Never publish a training tree.
"""
import argparse
from hashlib import file_digest, sha256
import html
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote
from zipfile import ZipFile, ZipInfo, ZIP_STORED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIER = ROOT / "extras/tier1"
PROGRAM = ("OPEN.html", "REHEARSE.html", "STUDY.html", "START_HERE.html")
REPO = "https://github.com/waseem-m/the-impossible-olympics/"

STYLE = """
html{color:#12243a;background:#fffdf8;font:17px/1.55 system-ui,sans-serif}
body{margin:2rem auto;max-width:57rem;padding:0 5%;overflow-wrap:anywhere}
a{color:#006a74;text-underline-offset:3px}h1,h2,h3{line-height:1.2}
table{display:block;overflow-x:auto;border-collapse:collapse}
td,th{padding:.6em;border-bottom:1px solid #bcccd4;text-align:left;vertical-align:top}
th,pre{background:#e7f1f3}pre{overflow:auto;padding:1em}img{max-width:100%}
nav{border-bottom:2px solid #006a74;padding-bottom:1em}
"""


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def registry(grading):
    with ZipFile(grading) as package:
        source = package.read("RobustRL/SOURCE.txt").decode().strip()
        if not re.fullmatch(re.escape(REPO)+r"tree/[0-9a-f]{40}", source):
            raise ValueError("Use the final grading ZIP from handin.py")
        if package.read("RobustRL/Report.pdf") != (HERE/"Report.pdf").read_bytes():
            raise ValueError("Course report is from another release")
        for item in package.read("RobustRL/SHA256SUMS").decode().splitlines():
            h, name = item.split("  ", 1)
            if h != sha256(package.read("RobustRL/"+name)).hexdigest():
                raise ValueError(name)
        return source.rsplit("/", 1)[1]


class Edition:
    def __init__(self, folder, grading, masters):
        self.rev = registry(grading)
        self.files = {}
        self.folder = folder
        self.masters = masters or TIER/"films"
        self.grading = grading
        self.notes = {}

    def emit(self, name, contents):
        p = self.folder/name
        if p.is_symlink() or not p.resolve().is_relative_to(self.folder):
            raise ValueError(name)
        data = contents.read_bytes() if isinstance(contents, Path) else contents
        if isinstance(data, str):
            data = data.encode()
        if name in self.files:
            if self.files[name] != sha256(data).hexdigest():
                raise ValueError("Name collision "+name)
            return
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            with p.open("xb") as stream:
                stream.write(data)
        if digest(p) != sha256(data).hexdigest():
            raise ValueError("Destination conflict "+name)
        self.files[name] = sha256(data).hexdigest()

    def races(self):
        sources = sorted((TIER/"films").glob("*.json"))
        if len(sources) != 8:
            raise ValueError("Wrong number of classroom heats")
        for src in sources:
            expected = json.loads(src.read_text())
            proof = self.masters/src.name
            record = json.loads(proof.read_text())
            movie = proof.with_suffix(".mp4")
            if record not in (expected, expected["master"]) or digest(movie) != record["sha256"]:
                raise ValueError("Film identity "+str(movie))
            self.emit("films/"+movie.name, movie)
            self.emit("films/"+proof.name, proof)

    def rewrite(self, addr):
        if addr.startswith(("#","https://","http://")):
            return addr
        path, mark, tag = addr.partition("#")
        src = (HERE/path).resolve()
        rel = src.relative_to(ROOT)
        if src.name in PROGRAM and src.parent==HERE:
            return src.name+mark+tag
        if src.suffix == ".mp4":
            name = "films/"+src.name
            if src.parent != TIER/"films":
                self.emit(name, src)
            return name
        if src.suffix == ".md":
            out = "notes/" + "-".join(rel.with_suffix(".html").parts)
            self.notes[src] = out
            return out+mark+tag
        if src.suffix in (".csv",".gz",".json"):
            name = "evidence/"+src.name
        elif src.suffix in (".pdf",".jpg"):
            name = ("history/" if "v1.1." in src.name else "") + src.name
        else:
            raise ValueError("Unmapped reference "+addr)
        self.emit(name, src)
        return name+mark+tag

    def note(self, src, name):
        def link(match):
            addr = html.unescape(match[2])
            if addr.startswith(("#","https://","http://","mailto:")):
                return match[0]
            path, sep, hashpart = addr.partition("#")
            target = (src.parent/path).resolve()
            if target in self.notes:
                href = Path(self.notes[target]).name
            elif "films/"+target.name in self.files:
                href = "../films/"+target.name
            elif "evidence/"+target.name in self.files:
                href = "../evidence/"+target.name
            else:
                href = REPO+"blob/"+self.rev+"/"+str(target.relative_to(ROOT))
            return match[1]+'="'+html.escape(href+sep+hashpart)+'"'
        body = subprocess.check_output(["pandoc","-f","gfm","-t","html5",str(src)],text=True)
        body = re.sub(r'(href|src)="([^"]+)"', link, body)
        title = html.escape(str(src.relative_to(ROOT)))
        frame = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width, initial-scale=1">'
                 f'<title>{title}</title><style>{STYLE}</style>'
                 '<nav><a href="../START_HERE.html">Home</a> · <a href="../STUDY.html">Study guide</a>'
                 f'<br><small>{title} · Further repository references require GitHub access.</small></nav>')
        self.emit(name, frame+body+'</html>')

    def build(self):
        self.races()
        self.emit("RobustRL.zip", self.grading)
        for page in PROGRAM:
            doc = (HERE/page).read_text().replace("const root='../../extras/tier1/films/';","const root='films/';")
            doc = re.sub(r"'(\.\./[^']+?\.mp4)'", lambda m: "'"+self.rewrite(m[1])+"'", doc)
            doc = re.sub(r'(href|src)="([^"]+)"', lambda m: m[1]+'="'+self.rewrite(m[2])+'"', doc)
            doc = doc.replace('<!-- PACKAGE -->','<a href="RobustRL.zip" download>Code and paper</a> · ')
            self.emit(page, doc)
        for sub in ("tables","accounting"):
            for src in sorted((TIER/"evidence"/sub).glob("*.csv")):
                self.emit("evidence/"+src.name, src)
        for rel in ("accounting/bill.json","segments.csv","tables/results.json"):
            self.emit("evidence/"+Path(rel).name, TIER/"evidence"/rel)
        for src, name in self.notes.items():
            self.note(src, name)
        self.check_links()
        self.emit("SHA256SUMS", "".join(f"{self.files[k]}  {k}\n" for k in sorted(self.files)))
        print("Verified", len(self.files), "classroom files and the grading package from", self.rev)

    def check_links(self):
        for name in self.files:
            if not name.endswith(".html"):
                continue
            page = self.folder/name
            for addr in re.findall(r'(?:href|src)="([^"]+)"', page.read_text()):
                if addr.startswith(("http:", "https:", "mailto:", "data:")):
                    continue
                ref, _, fragment = addr.partition("#")
                path = (page.parent/unquote(ref)).resolve() if ref else page
                if path.relative_to(self.folder).as_posix() not in self.files:
                    raise ValueError((name, addr))
                if fragment and ('id="'+unquote(fragment)+'"') not in path.read_text():
                    raise ValueError((name, fragment))

    def archive(self, destination):
        with ZipFile(destination, "x", compression=ZIP_STORED) as z:
            for name in sorted(self.files):
                info = ZipInfo("Impossible_Olympics/"+name, (2026,12,23,3,4,20))
                info.external_attr = 0o100644 << 16
                z.writestr(info, (self.folder/name).read_bytes())
        with ZipFile(destination) as z:
            for name, h in self.files.items():
                if sha256(z.read("Impossible_Olympics/"+name)).hexdigest() != h:
                    raise ValueError(name)
        print("Verified archive",digest(destination))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--grading", type=Path, required=True)
    p.add_argument("--masters", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    doc = Edition(a.output.resolve(), a.grading, a.masters)
    doc.build()
    if a.archive:
        doc.archive(a.archive)
