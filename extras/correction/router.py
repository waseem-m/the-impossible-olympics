"""Immutable entrypoint. Resolve one launch manifest before exec, including audits."""
import os,sqlite3,sys,json,hashlib
from pathlib import Path

def resolve(home,job,kind):
    local=home/'rl-correction-local/r41'
    pointer=local/'active.json'
    if kind=='audit41':
        pointer=local/('chain-build.json' if job.startswith('audit41/proof/') else 'check-build.json')
    raw=pointer.read_bytes()
    grant=json.loads(raw)
    src=Path(grant['path'])
    if src.resolve()!=src or src.parents[1]!=home or src.name!='extras' or not src.parent.name.startswith('rl-correction'):
        raise ValueError('unregistered path')
    if not grant.get('all') and kind not in grant.get('kinds',[]):raise ValueError('unauthorized task')
    for f,h in grant['files'].items():
        if hashlib.sha256((src/f).read_bytes()).hexdigest()!=h:raise ValueError('unreviewed release change '+f)
    os.environ['R41_LAUNCH']=hashlib.sha256(raw).hexdigest()
    os.environ['R41_HEAD']=grant['head']
    return src

if __name__=='__main__':
    home=Path(__file__).resolve().parents[3]
    local=home/'rl-correction-local'
    token=sys.argv[-2]
    with sqlite3.connect('file:'+str(local/'work.sqlite')+'?mode=ro',uri=True,timeout=5) as db:
        job,kind=db.execute("SELECT id,kind FROM task WHERE token=? AND status='active'",(token,)).fetchone()
    src=resolve(home,job,kind)
    os.chdir(src)
    os.execv(str(src/'run'),['run',*sys.argv[1:]])
