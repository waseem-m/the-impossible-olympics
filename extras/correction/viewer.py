"""Incremental Population Arena export. A different board, asset root, port and identity."""
import fcntl, os, time, gzip
from pathlib import Path
from .provenance import OUT,LOCAL,semantics,digest,checksum,check
from .inventory import read,HOME
from .contracts import GRID,RUNS,NEW,ARMS,SEEDS,crit,MIX_B
from .studies import ROOT,work,info,beat
from population import store as s, inventory as lib, server, scoring, evidence

SITE=OUT/'arena'
def configure():
    s.LOCAL=SITE
    s.BULK=SITE/'bundles'
    s.FINAL=ROOT
    s.init()
    for original in (HOME/'rl-population-local').glob('art*-*.jpg'):
        link=SITE/original.name
        try:link.symlink_to(original)
        except FileExistsError:pass

def meta(i,r,**kw):
    x=dict(lib.public(i,r),**kw)
    x['identity']=digest([semantics(),x['identity']])
    return [r,x]

def emit(i,record,m,course):
    spec=lib.spec(i,[record,m],course)
    key=s.digest([1,spec['identity'],course])
    with s.db() as db:
        row=db.execute("SELECT status,summary FROM jobs WHERE id=?",(key,)).fetchone()
        if row and row[0]=='ready':
            import json
            check(checksum(s.pack(key)),json.loads(row[1])['sha'],'replay checksum')
            return
        db.execute('INSERT OR IGNORE INTO jobs(id,spec,priority) VALUES(?,?,1)',(key,s.dump(spec)))
    begin=time.monotonic()
    out=scoring.simulate(spec)
    out.update(identity=m['identity'],revision=semantics())
    s.commit(key,out,time.monotonic()-begin)
    beat()

def tape_set(entries,spots=False):
    for i,(record,m) in entries.items():
        scenarios=[scoring.diagnostic(x) for x in scoring.SPOTS] if spots else [
            scoring.course('biped','hurdles',n,tier) for n in (1,2) for tier in ('ordinary','hard')]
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
            if db.execute("select 1 from jobs where status!='ready' limit 1").fetchone():
                # Other bundles may still be encoding. Published playlists must be ready.
                check(db.execute("select count(*) from refs join jobs on job=id where status!='ready'").fetchone()[0],
                      0,'ready playlists')
    return dict(actors=len(roster),profiles=len(entries))

def anchors(ids,spacing=False):
    configure()
    entries={}
    for i in ids:
        real=MIX_B if i=='Mix2B' else i
        entries[i]=meta(i,info(real),name=lib.DISPLAY[i],age=0,seed=None,career=i,parent=i,group='frozen',width=0)
    tape_set(entries,spacing)
    return update(entries,{},spacing)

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
    check(set(selected['selected'])-entries.keys(),set(),'visual candidates')
    updates={'selection':{stage:selected}}
    for i,entry in entries.items():
        if (MIX_B if i=='Mix2B' else i) not in lock['records']:continue
        for n in (1,2):metrics(updates,entry,i,stage,n,root,proof)
        beat()
    return update({},updates)

def serve():
    from http.server import ThreadingHTTPServer
    configure()
    if not (SITE/'actors.json').is_file():raise SystemExit('No corrected field is ready yet. Use the historical player.')
    class Player(server.Player):
        def handle_api(self):
            if self.path.startswith(('/api/custom','/api/cancel')):return self.send_error(405)
            super().handle_api()
    print('Corrected Population Arena · http://127.0.0.1:8730/')
    ThreadingHTTPServer(('127.0.0.1',8730),Player).serve_forever()
if __name__=='__main__':serve()
