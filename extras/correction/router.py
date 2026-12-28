"""Exec only. Preserve the same PID, slot argument, cgroup and scheduler lease."""
import os,sqlite3,sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
home=HERE.parents[1]
local=home/'rl-correction-local'
token=sys.argv[-2]
with sqlite3.connect('file:'+str(local/'work.sqlite')+'?mode=ro',uri=True,timeout=5) as db:
    job,kind=db.execute("SELECT id,kind FROM task WHERE token=? AND status='active'",(token,)).fetchone()
src=home/'rl-correction/extras'
opt=local/'r41/active.json'
if kind=='audit41':
    src=HERE
elif opt.exists():
    grant=json.loads(opt.read_bytes())
    if grant.get('all') or kind in grant.get('kinds',[]):
        src=Path(grant['path'])
        if src!=HERE:raise ValueError('unregistered path')
        for f,h in grant['files'].items():
            if hashlib.sha256((src/f).read_bytes()).hexdigest()!=h:
                raise ValueError('unreviewed release change '+f)
os.chdir(src)
os.execv(str(src/'run'),['run',*sys.argv[1:]])
