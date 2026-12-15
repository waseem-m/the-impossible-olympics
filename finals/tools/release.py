"""Build local distribution packages from a clean committed tree. No network access."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit
import json
import subprocess
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'delivery'
MEDIA='stadium/video/'
EXTRACT='Olympics/'
SAVED=('evidence/','generated/validation/','generated/tables/','generated/media/','generated/figures/','live/roster/','generated/display/20-81001/','report/')
SHARED=('generated/figures/','generated/tables/','generated/display/20-81001/')
NOTICES=('CREDITS.md','vendor/gymnasium-LICENSE','vendor/stable_baselines3-LICENSE','stadium/fonts/OFL.txt')


def value(*args):
    return subprocess.check_output(args,cwd=ROOT).decode().strip()


def digest(path):
    with path.open('rb') as f:
        h=sha256()
        while block:=f.read(2**20):
            h.update(block)
        return h.hexdigest()


def groups():
    assert not value('git','status','--porcelain','--untracked-files=normal'),'Commit changes before making the archive.'
    source=set(value('git','ls-files','-z').rstrip('\0').split('\0'))
    assert {'README.md','START_HERE.html','REPRODUCE.md','tools/reproduce.sh'}<=source
    def files(folder):
        return {f.relative_to(ROOT).as_posix() for f in (ROOT/folder).rglob('*') if f.is_file()}
    assert (ROOT/'generated/validation/tuning/verified.json').is_file()
    for name in ('Impossible_Olympics.docx','Impossible_Olympics.pdf'):
        assert (ROOT/'report'/name).is_file()
    for filename,marker in (('xml-replay.log',"'branches': 55296, 'off_diagonal': 27648"),
                            ('reward-replay.log','Independent reward replay passed for 2883 races.')):
        lines=(ROOT/'generated/validation'/filename).read_text().splitlines()
        assert marker in lines[-1],filename
    research=source.copy()
    for directory in SAVED:
        research.update(files(directory))
    research.update(f'stadium/cache/{f}.json' for f in ('loophole','rewards','verified','methods'))
    research.update('generated/stride/release/'+f for f in ('runners.json','lane0.npz','lane1.npz','lane2.npz'))
    research.update(f'generated/chapters/{f}' for f in ('notes.json','timing.csv'))
    research.update(['classroom/Presenter.pdf','stadium/measurements.csv','generated/runtime.json'])
    classroom={f for f in source if f.startswith('classroom/') and not f.endswith('.py')}
    classroom.update(NOTICES)
    classroom.update(f for f in research if f.startswith(SHARED))
    classroom.update(('START_HERE.html','classroom/Presenter.pdf','report/Impossible_Olympics.pdf'))
    videos=files(MEDIA)
    assert len(videos)==16 and all(f.endswith('.mp4') for f in videos),videos
    classroom.update(videos)
    classroom.update(f"generated/showreel/live-{name}.mp4" for name in ("cup","legs"))
    assert all((ROOT/f).is_file() and not (ROOT/f).is_symlink() for f in classroom|research)
    assert all('..' not in Path(k).parts and not Path(k).is_absolute() for k in classroom|research)
    return source,research,classroom


class Assets(HTMLParser):
    def __init__(self,page):
        super().__init__()
        self.page=page
        self.files=set()

    def handle_starttag(self,tag,attrs):
        for name,val in attrs:
            if name not in ('href','src','poster') or not val:
                continue
            ref=urlsplit(val)
            if ref.scheme:
                assert ref.scheme in ('data','https','http')
                continue
            if ref.path:
                self.files.add(((ROOT/self.page).parent/unquote(ref.path)).resolve().relative_to(ROOT).as_posix())


def check_static(classroom):
    for page in ('START_HERE.html','classroom/index.html','classroom/check.html','generated/figures/index.html','generated/display/20-81001/index.html'):
        p=Assets(page)
        p.feed((ROOT/page).read_text(encoding='utf8'))
        assert not p.files-classroom,(page,p.files-classroom)
    # Presenter notes are used as a video fallback on systems without browser playback.
    import re
    for address in re.findall(r'\]\(([^)]+)\)', (ROOT/'classroom/SPEAKER.md').read_text()):
        assert ((ROOT/'classroom'/address).resolve().relative_to(ROOT).as_posix()) in classroom,address
    for title in ('legs','cup'):
        info=json.loads((ROOT/'generated/display/20-81001'/('live-'+title+'.json')).read_text())
        assert digest(ROOT/'generated/showreel'/('live-'+title+'.mp4'))==info['sha256']
    facts=(ROOT/'classroom/facts.js').read_text().strip().split(' = ',1)[1].removesuffix(';')
    payload=json.loads(facts)
    selected=payload['clips']
    reels=payload['reels']
    assert len(reels)==18
    for key,item in reels.items():
        film=(ROOT/'classroom'/item['path']).resolve().relative_to(ROOT).as_posix()
        assert film in classroom and film.endswith('/'+key+'.mp4')
    assert len(selected)==len(set(selected))==14
    for name in [*selected,'cup-moon','cup-ice']:
        file=MEDIA+name+'.mp4'
        assert file in classroom
        info=json.loads((ROOT/'generated/media'/(name+'.json')).read_text())
        assert digest(ROOT/file)==info['sha256']


def build(label,files,extra=None):
    dest=OUT/f'Impossible_Olympics_{label}.zip'
    if dest.exists():
        raise FileExistsError(dest)
    tree={name:ROOT/name for name in files}
    tree.update(extra or {})
    hashes={name:digest(path) for name,path in sorted(tree.items())}
    sums=''.join(f'{v}  {k}\n' for k,v in hashes.items())
    header='SHA256SUMS' if label=='Research' else label.lower()+'.sha256'
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        temp=Path(work)/dest.name
        with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for key in hashes:
                path=tree[key]
                fast=path.suffix in ('.zip','.bundle','.png','.jpg','.mp4','.docx','.pdf','.npz')
                archive.write(path,EXTRACT+key,compress_type=zipfile.ZIP_STORED if fast else zipfile.ZIP_DEFLATED)
            archive.writestr(EXTRACT+header,sums)
        with zipfile.ZipFile(temp) as archive:
            assert len(archive.namelist())==len(hashes)+1
            assert archive.read(EXTRACT+header).decode()==sums
            for name,h in hashes.items():
                with archive.open(EXTRACT+name) as f:
                    test=sha256()
                    while chunk:=f.read(2**20):
                        test.update(chunk)
                    assert test.hexdigest()==h,name
        temp.rename(dest)
    print(label,len(hashes),'files',round(dest.stat().st_size/1e6,1),'MB',digest(dest),flush=True)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='Validate manifest and site links without writing files')
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError('Run with assertions enabled to verify the archive.')
    source,research,classroom=groups()
    check_static(classroom)
    print('Commit',value('git','rev-parse','HEAD'),'source, research, classroom files:',
          len(source),len(research),len(classroom))
    if a.check:
        return
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        history=Path(tmp)/'source-history.bundle'
        subprocess.run(['git','bundle','create',str(history),'--branches','HEAD'],cwd=ROOT,check=True)
        subprocess.run(['git','bundle','verify',str(history)],cwd=ROOT,check=True)
        packages=[
            build('Source',source),
            build('Research',research,{history.name:history}),
            build('Classroom',classroom)
        ]
    with (OUT/'SHA256SUMS').open('x',encoding='utf8') as stream:
        for file in packages:
            stream.write(f'{digest(file)}  {file.name}\n')


if __name__=='__main__':
    main()
