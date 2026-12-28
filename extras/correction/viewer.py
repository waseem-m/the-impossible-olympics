"""Incremental Population Arena export. A different board, asset root, port and identity."""
import fcntl, os, time, gzip, shutil, json
from pathlib import Path
from .provenance import CLOSE,OUT,LOCAL,semantics,digest,checksum,check
from .inventory import read,HOME
from .ledger import Board,allowed
from .contracts import START,END,GRID,RUNS,NEW,ARMS,SEEDS,crit,MIX_B
from .studies import ROOT,work,info,beat
from population import store as s, inventory as lib, server, scoring, evidence

SITE=OUT/'arena'
def configure(offline=False):
    s.LOCAL=SITE
    s.BULK=SITE/'bundles'
    s.FINAL=ROOT
    if offline:return
    s.init()
    (SITE/'enabled').touch(exist_ok=True)
    for original in (HOME/'rl-population-local').glob('art*-*.jpg'):
        link=SITE/original.name
        try:link.symlink_to(original)
        except FileExistsError:pass

def meta(i,r,**kw):
    x=dict(lib.public(i,r),**kw)
    x['identity']=digest([semantics(),x['identity']])
    return [r,x]

def repeat_courses(n):
    # One fixed layout, four matched reset keys. All are exhibition-only.
    return [dict(scoring.course('biped','hurdles',n,'hard',40),key=1722500040+j) for j in range(4)]

def emit(i,record,m,course):
    spec=lib.spec(i,[record,m],course)
    key=s.digest([1,spec['identity'],course])
    with s.db() as db:
        row=db.execute("SELECT status,summary FROM jobs WHERE id=?",(key,)).fetchone()
        if row and row[0]=='ready':
            d=json.loads(row[1])
            check(checksum(s.pack(key)),d['sha'],'replay checksum')
            check(d['identity'],m['identity'],'replay identity')
            check(d['revision'],semantics(),'renderer adapter')
            check(s.digest(d['course']),s.digest(course),'saved race')
            return
        db.execute('INSERT OR IGNORE INTO jobs(id,spec,priority) VALUES(?,?,1)',(key,s.dump(spec)))
    from .inventory import valid_source
    valid_source(record)
    check(m['identity'],meta(i,record)[1]['identity'],'actor interface')
    begin=time.monotonic()
    out=scoring.simulate(spec)
    out.update(identity=m['identity'],revision=semantics())
    s.commit(key,out,time.monotonic()-begin)
    beat()

def tape_set(entries,spots=False):
    for i,(record,m) in entries.items():
        scenarios=[scoring.diagnostic(x) for x in scoring.SPOTS] if spots else [
            scoring.course('biped','hurdles',n,tier) for n in (1,2) for tier in ('ordinary','hard')]
        if not spots and (m['group']=='frozen' or m['age'] in (START,END)):
            scenarios.extend(c for n in (1,2) for c in repeat_courses(n))
        for c in scenarios:emit(i,record,m,c)

def path_or(p,default):return s.read(p) if p.exists() else default
def update(entries,stats,spacing=False):
    with (SITE/'write.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        roster=path_or(SITE/'actors.json',{})
        doc=path_or(SITE/'metrics.json',dict(grid=list(GRID),selection={},diagnostics={},corrected=True))
        for i,v in entries.items():
            if i in roster:check(roster[i][1]['identity'],v[1]['identity'],'immutable exhibit')
            roster[i]=v
        for group,fields in stats.items():doc.setdefault(group,{}).update(fields)
        s.atomic(SITE/'actors.json',s.dump(roster).encode())
        s.atomic(SITE/'metrics.json',s.dump(doc).encode())
        with s.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if spacing:
                for x in scoring.SPOTS:
                    lib.playlist(db,'gap'+str(x),f'Corrected · Living duel · {x:g} m','lab',roster,
                           [(i,scoring.diagnostic(x)) for i in ('Living','Fast')],1,spot=x)
            grid=[i for i,(_,m) in roster.items() if m['group']=='critic']
            if grid:
                group=[i for i in [*ARMS,'Living','Mix2B'] if i in roster]+grid
                for n in (1,2):
                    for tier in ('ordinary','hard'):
                        c=scoring.course('biped','hurdles',n,tier)
                        lib.playlist(db,'width'+str(n)+tier,f'Corrected · {24*n} m · {tier}','crit',
                            roster,[(k,c) for k in group],3,history='critic')
                    for age in (START,END):
                        fixed=[i for i in grid if roster[i][1]['age']==age]
                        if not fixed:continue
                        fixed.extend(i for i in ARMS if i in roster)
                        lib.playlist(db,'resets-'+str(n)+'-'+str(age),
                            f'Corrected · {24*n} m · {age/1e6:.2f}M + parents · 4 matched resets','lab',
                            roster,[(i,c) for i in fixed for c in repeat_courses(n)],3,repeated=4)
            if db.execute("select 1 from jobs where status!='ready' limit 1").fetchone():
                # Other bundles may still be encoding. Published playlists must be ready.
                check(db.execute("select count(*) from refs join jobs on job=id where name not like 'custom-%' and status!='ready'").fetchone()[0],
                      0,'ready playlists')
    return dict(actors=len(roster),profiles=len(entries))

def anchors(ids,spacing=False):
    configure()
    entries={}
    for i in ids:
        real=MIX_B if i=='Mix2B' else i
        entries[i]=meta(i,info(real),name=lib.DISPLAY[i],age=0,seed=None,career=i,parent=i,group='frozen',width=0)
    tape_set(entries,spacing)
    return update(entries,{} if spacing else frozen_panels(entries),spacing)

def frozen_panels(entries,existing=None):
    """Backfill only from verified source receipts. Never use the spacing demonstrations."""
    from critic_study import core
    stats={}
    for i,entry in entries.items():
        r,m=entry
        if m['group']!='frozen':continue
        actor=MIX_B if i=='Mix2B' else i
        for t in ('dev','validation'):
            for n in (1,2):
                if i in (existing or {}).get(t+str(n),{}):continue
                core.verify_rows(ROOT,t,n,actor,r)
                metrics(stats,entry,i,t,n,ROOT)
                expected=read(ROOT/'races'/t/str(n)/(actor+'.proof'))['sha']
                check(stats[t+str(n)][i]['receipts'],[expected],'parent evidence')
    return stats

def backfill():
    roster=path_or(SITE/'actors.json',{})
    # A spacing-only export can precede the panel tasks.
    if not set(ARMS).issubset(roster):return
    stats=frozen_panels(roster,path_or(SITE/'metrics.json',{}))
    if stats:update({},stats)

def metrics(table,entry,i,stage,n,root,seal=None):
    r,m=entry
    actual=MIX_B if i=='Mix2B' else i
    parent=m.get('parent')
    rows,proof=evidence.aggregate(root,stage,n,actual,r,seal)
    contrasts=parent in ARMS and parent!=i
    ref=evidence.aggregate(root,stage,n,parent,info(parent),seal)[0] if contrasts else rows
    result={k:evidence.metric(xs,ref[k]) for k,xs in rows.items()}
    if not contrasts:
        for values in result.values():values['pace']=None
    result['receipts']=proof
    table.setdefault(stage+str(n),{})[i]=result

def checkpoint(career,age):
    configure()
    study=next(((p,w) for p,w,s in RUNS+NEW if crit(p,w,s)[0]==career),None)
    if not study:
        if career==MIX_B.rsplit('-',2)[0] and age==GRID[6]:return anchors(['Mix2B'])
        return {}
    p,w=study
    backfill()
    entries={};stats={'diagnostics':{}}
    for s0 in SEEDS:
        i=f'{career}-{s0}-{age}';r=info(i)
        tag='III' if (p,w,s0) in NEW else 'II'
        entries[i]=meta(i,r,name=f'{lib.DISPLAY[p]} · {w} · {s0}',parent=p,age=age,seed=s0,
                        width=w,study=tag,group='critic',career=f'{p}-{w}-{s0}')
        d=read(ROOT/'diagnostics'/f'{i}.json')
        stats['diagnostics'][i]={k:d[k] for k in ('rmse','bias','explained_variance','actor_delta_l2')}
        for t in ('dev','validation'):
            for n in (1,2):metrics(stats,entries[i],i,t,n,ROOT)
    tape_set(entries)
    return update(entries,stats)

def confirmed(stage):
    if stage=='Final':return {}
    configure()
    backfill()
    root=work(stage)
    selection=read(root/'selection.json')
    lock=read(root/'confirmation-lock.json')
    proof=checksum(root/'confirmation-lock.json')
    check(lock['selection'],checksum(root/'selection.json'),'sealed picks')
    check(read(root/'complete.json')['verdict'],checksum(root/'verdict.json'),'sealed result')
    entries=read(SITE/'actors.json')
    # Only complete rosters are selectable. The original and fallback sets have separate roles.
    selected={k:[d[r] for d in selection['choices'].values()] for k,r in
              [('selected','registered'),('qualified','qualified')]}
    selected['nominees']=list(selection['nominees'].values())
    selected['deployment']=[i for i in selection['deployment'].values() if i]
    check(set(selected['selected'])-entries.keys(),set(),'visual candidates')
    updates={'selection':{stage:selected}}
    for i,entry in entries.items():
        if (MIX_B if i=='Mix2B' else i) not in lock['records']:continue
        for n in (1,2):metrics(updates,entry,i,stage,n,root,proof)
        beat()
    return update({},updates)

def capacity():
    return time.time()<CLOSE and Path('/mnt/shared').is_mount() and s.LOCAL==SITE and s.BULK==SITE/'bundles' and \
        allowed(shutil.disk_usage('/mnt/shared').free,shutil.disk_usage(SITE).free,0,visual=1)

def schedule(b):
    """Two serial lanes in the same shared queue. Cancellation cannot cancel a science job."""
    with s.db() as db:
        rows=db.execute("""SELECT DISTINCT j.id FROM jobs j JOIN refs r ON j.id=r.job
            WHERE r.name LIKE 'custom-%' AND status='pending' ORDER BY j.id""").fetchall()
    if not rows:return
    with b.transaction():
        chains=[None,None]
        prior=list(b.db.execute("""SELECT id,params FROM task WHERE kind='exhibit41'
                        AND status in ('ready','active') ORDER BY rowid"""))
        present=set()
        for task,params in prior:
            q=json.loads(params)
            present.add(q['key'])
            chains[q['lane']]=task
        for j,(key,) in enumerate(rows):
            if key in present:continue
            lane=j%2
            count=b.db.execute("SELECT count(*) FROM task WHERE id LIKE ?",('exhibit41/'+key+'/%',)).fetchone()[0]
            if count>=3:continue
            task='exhibit41/'+key+'/'+str(count)
            b.add(task,'exhibit41',0,dict(key=key,lane=lane),[chains[lane]] if chains[lane] else [])
            chains[lane]=task

def submit(params):
    response=server.custom(params,capacity=capacity)
    schedule(Board())
    return response

def consume41(key,lane):
    configure()
    with s.db() as db:
        row=db.execute("""SELECT * FROM jobs WHERE id=? AND EXISTS
             (SELECT 1 FROM refs WHERE job=? AND name LIKE 'custom-%')""",(key,key)).fetchone()
    if not row:return dict(cancelled=True)
    spec=json.loads(row['spec']);i=spec['id']
    r,m=s.read(SITE/'actors.json')[i]
    check(key,s.digest([1,m['identity'],spec['course']]),'requested course')
    check(spec,lib.spec(i,[r,m],spec['course']),'requested policy')
    try:
        emit(i,r,m,spec['course'])
    except Exception as ex:
        with s.db() as db:
            db.execute("UPDATE jobs SET status='failed',error=? WHERE id=? AND status!='ready'",(str(ex)[:240],key))
        return dict(key=key,exhibition_error=str(ex)[:240])
    return dict(key=key,sha=checksum(s.pack(key)),actor=m['identity'])

class Player(server.Player):
    submit=staticmethod(submit)

    def playback_only(self):
        return getattr(self.server,'offline',False) or time.time()>=CLOSE

    def catalog(self):
        data=server.listings()
        data.update(offline=self.playback_only(),cutoff=CLOSE)
        if data['offline']:
            data['lists']=[q for q in data['lists'] if not q.get('custom') and q['ready']==q['size']]
        return data

    def handle_api(self):
        if self.playback_only() and self.command=='POST' and self.path.split('?')[0]!='/api/pack':
            raise ValueError('Playback only. Choose a prepared race.')
        return super().handle_api()

def serve(offline=False):
    from http.server import ThreadingHTTPServer
    offline=offline or time.time()>=CLOSE
    configure(offline=offline)
    if not (SITE/'actors.json').is_file():raise SystemExit('No corrected field is ready yet. Use the historical player.')
    if not offline:
        backfill()
        schedule(Board())
    with ThreadingHTTPServer(('127.0.0.1',8730),Player) as http:
        http.offline=offline
        print('Corrected Population Arena · http://127.0.0.1:8730/', '· prepared playback only' if offline else '')
        http.serve_forever()
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true',help='Serve prepared fields without submitting jobs')
    serve(parser.parse_args().offline)
