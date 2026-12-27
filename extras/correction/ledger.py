"""Single-writer admissions inside the existing generic flock. SQLite survives SIGKILL."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from .provenance import LOCAL, TRAIN_END, CLOSE, digest, check

DDL = """
CREATE TABLE IF NOT EXISTS task (
 id TEXT PRIMARY KEY, kind TEXT, rank INT, training INT, params TEXT,
 status TEXT DEFAULT 'ready', failures INT DEFAULT 0,
 token TEXT, pid INT, birth TEXT, t REAL, finish REAL, receipt TEXT);
CREATE INDEX IF NOT EXISTS pending ON task(status,rank);
CREATE TABLE IF NOT EXISTS needs (
 id TEXT, dep TEXT, PRIMARY KEY (id,dep));
CREATE TABLE IF NOT EXISTS attempt (
 token TEXT PRIMARY KEY, id TEXT, start REAL, finish REAL, status TEXT, detail TEXT);
"""
def generation(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (ValueError, FileNotFoundError,ProcessLookupError):
        return None

def keyfile(root, job, suffix):
    return root/(hashlib.sha256(job.encode()).hexdigest()+suffix)

def atomic(path,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.part')
    with tmp.open('w') as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def allowed(free_shared,free_local,projected,visual=0,other=(0,0)):
    # Reserve one uncommitted burst per slot, extra scratch for renders and the
    # complete remaining local production envelope (already written data not counted).
    g=1<<30
    return (free_shared > 25*g+max(21*(g//8),projected)+3*g//2+visual*g//4+other[0]
            and free_local > 21*g+21*(g//8)+visual*g//4+other[1])

def allocate(upstream,visual,needed,generic_busy,visual_busy,corrected_busy,limit=21):
    """Return target count for each pool and physically free slots. Never count a yield twice."""
    spare=max(0,limit-upstream)
    pop=min(visual,spare)
    corrected=min(needed,max(0,spare-max(pop,visual_busy)))
    generic=max(0,spare-max(pop,visual_busy)-max(corrected,corrected_busy))
    free=max(0,spare-visual_busy-generic_busy-corrected_busy)
    return pop,corrected,generic,free

class Board:
    def __init__(self,root=LOCAL):
        self.root=root
        root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(root/'work.sqlite',isolation_level=None,timeout=2.)
        self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(DDL)

    @contextlib.contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            self.db.rollback()
            raise

    def add(self,i,kind,rank,args,requires=(),training=False):
        val=json.dumps(args,sort_keys=True)
        if self.db.execute('INSERT OR IGNORE INTO task(id,kind,rank,training,params) VALUES(?,?,?,?,?)',
                          (i,kind,rank,int(training),val)).rowcount:
            self.db.executemany('INSERT INTO needs VALUES(?,?)',[(i,d) for d in set(requires)])
        else:
            check(tuple(self.db.execute('SELECT kind,rank,training,params FROM task WHERE id=?',(i,)).fetchone()),
                  (kind,rank,int(training),val),'changed task')
            check({r[0] for r in self.db.execute('SELECT dep FROM needs WHERE id=?',(i,))},set(requires),'changed prerequisites')

    def eligible(self,n,now=None):
        now=time.time() if now is None else now
        if now>=CLOSE or (self.root/'hold').exists():return []
        return self.db.execute("""SELECT * FROM task t WHERE status='ready'
            AND training<=? AND NOT EXISTS (SELECT 1 FROM needs n LEFT JOIN task p ON n.dep=p.id
             WHERE n.id=t.id AND (p.status IS NULL OR p.status!='done'))
             ORDER BY rank,t.rowid LIMIT ?""",(int(now<TRAIN_END),n)).fetchall()

    def claim(self,i):
        token=uuid.uuid4().hex
        now=time.time()
        with self.transaction():
            ok=self.db.execute("""UPDATE task SET status='active',token=?,t=?,pid=NULL,birth=NULL
                WHERE id=? AND status='ready' AND NOT EXISTS
                (SELECT 1 FROM needs n LEFT JOIN task p ON n.dep=p.id
                  WHERE n.id=? AND (p.status IS NULL OR p.status!='done'))""",(token,now,i,i)).rowcount
            if not ok:return
            self.db.execute('INSERT INTO attempt VALUES(?,?,?,NULL,"active",NULL)',(token,i,now))
        return token

    def bind(self,token,pid):
        res=self.db.execute("UPDATE task SET pid=?,birth=? WHERE token=? AND status='active' AND (pid is NULL OR pid=?)",
                          (pid,generation(pid),token,pid))
        if res.rowcount!=1:raise RuntimeError('lost task ownership')

    def end(self,token,status,detail=''):
        with self.transaction():
            row=self.db.execute("SELECT * FROM task WHERE token=? AND status='active'",(token,)).fetchone()
            if not row:return
            now=time.time()
            fails=row['failures']+int(status=='error')
            new='done' if status=='done' else ('blocked' if fails>=3 else 'ready')
            self.db.execute('UPDATE task SET status=?,failures=?,finish=?,receipt=? WHERE token=?',
                      (new,fails,now,detail if new=='done' else None,token))
            self.db.execute('UPDATE attempt SET finish=?,status=?,detail=? WHERE token=?',(now,status,detail[-2000:],token))

    def reconcile(self):
        for r in self.db.execute("SELECT * FROM task WHERE status='active'").fetchall():
            if r['pid'] and r['birth'] and generation(r['pid'])==r['birth']:continue
            if not r['pid'] and time.time()-r['t']<20:continue
            self.end(r['token'],'error','orphan, verify last published checkpoint before retry')
