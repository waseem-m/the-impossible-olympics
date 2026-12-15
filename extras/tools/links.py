"""Validate the static offline files, relative references and generated programme."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit,unquote
import re

ROOT=Path(__file__).resolve().parents[1]


class Local(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs=[]
        self.ids=[]
        self.css=[]
        self.in_style=False

    def handle_starttag(self,tag,attrs):
        parsed=dict(attrs)
        if "id" in parsed:
            self.ids.append(parsed["id"])
        for fld in ("href","src","poster"):
            if fld in parsed:
                self.refs.append(parsed[fld])
        if tag=="style":
            self.in_style=True
        if "style" in parsed:
            self.css.append(parsed["style"])

    def handle_endtag(self,tag):
        if tag=="style":
            self.in_style=False

    def handle_data(self,text):
        if self.in_style:
            self.css.append(text)


def resource(path,url,base,*,text=False):
    loc=urlsplit(url)
    if loc.scheme in ("http","https") and text:
        return None
    if loc.scheme=="data":
        return None
    assert not (loc.scheme or loc.netloc or loc.path.startswith("/")),(path,url)
    target=(path.parent/unquote(loc.path)).resolve() if loc.path else path
    assert target.is_relative_to(base),(target,url)
    return target


def verify(base=ROOT,*,draft=False):
    base=base.resolve()
    pages=sorted(base.glob("*.html"))
    assert len(pages)>=7
    available={}
    checks=[]
    failed=[]
    expr=re.compile(r'url\(\s*([\'"]?)(.*?)\1\s*\)',re.I)
    def style(src,text):
        for _,file in expr.findall(text):
            checks.append((src,file,False))
    for page in pages:
        parsed=Local()
        parsed.feed(page.read_text(encoding="utf8"))
        parsed.close()
        repeated={k for k,n in Counter(parsed.ids).items() if n>1}
        assert not repeated,(page,repeated)
        checks.extend((page,u,False) for u in parsed.refs)
        for chunk in parsed.css:
            style(page,chunk)
        available[page]=set(parsed.ids)
    for f in (base/"player").glob("*.css"):
        style(f,f.read_text())
    for file in [*base.glob("*.md"),*base.glob("design/*.md"),base/"live"/"README.md"]:
        if file.exists():
            for link in re.findall(r'\[[^\]]+\]\(([^)]+)\)',file.read_text()):
                checks.append((file,link,True))
    payload=base/"player"/"programme.js"
    programme=json.loads(payload.read_text().strip().removeprefix("window.PROGRAMME=").removesuffix(";"))
    home=base/"START_HERE.html"
    tags=[item["name"] for item in programme]
    assert len(tags)==len(set(tags)) and tags
    available[home].update(tags)
    for film in programme:
        for key in ("mp4","art","thumb","details"):
            checks.append((home,film[key],False))
    if not draft:
        assert tags[0]=="Classroom_90"
        assert set(("photo-review","height-shuffled-81001","race-pool","steps-walk","race-cat","race-mix"))<=set(tags)
        for i in range(94001,94101):
            checks.append((home,f"player/challenge/start-{i}.js",False))
        for task in ("cat","walk"):
            for level in ("high","varied"):
                for number in range(94001,94101):
                    checks.append((home,f"player/courses/{task}-{level}-{number}.js",False))
            for number in (81001,*range(92801,92825)):
                checks.append((home,f"player/late/{task}-{number}.js",False))
        for sub in ("courses","practice/courses"):
            for art in ("crowd","surface","rail"):
                checks.append((home,f"player/{sub}/{art}.jpg",False))
        for task in ("pool","physics","cat","walk"):
            checks.append((home,"results/comparison/"+task+"/starts.csv",False))
        for image in ("0.jpg","1.jpg","2.jpg","3.jpg"):
            checks.append((home,"player/worlds/"+image,False))
        for file in ("player/challenge/stadium.jpg","player/pool/lane.jpg"):
            checks.append((home,file,False))
    for page,url,md in checks:
        dest=resource(page,url,base,text=md)
        if dest is None:
            continue
        if not dest.exists() or dest.is_file() and not dest.stat().st_size:
            failed.append((page.relative_to(base).as_posix(),url))
            continue
        part=unquote(urlsplit(url).fragment)
        if part and dest in available and part not in available[dest]:
            failed.append((page.relative_to(base).as_posix(),url))
    for item in sorted(set(failed)):
        print("Missing",*item)
    print(len(pages),"HTML pages,",len(tags),"programme entries,",len(checks),"references,",len(failed),"unresolved")
    if not draft and failed:
        raise ValueError("Cannot release a site with broken links")
    return len(checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft",action="store_true")
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    verify(a.root,draft=a.draft)

