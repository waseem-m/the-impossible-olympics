"""Write-ahead record for one writer per career. State sidecar commits last."""
import json, os, time
from pathlib import Path
from .provenance import check, checksum, semantics, writer, digest, packet_ok
from tier1.common import read, safe_write, save

def sync(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def put(path,rec):
    if path.exists():
        check(read(path),rec,'immutable transaction')
    else:save(path,rec)
    sync(path.parent)

def recover(path,job_sha,hook=lambda _:None):
    pending=path/'pending-r41.json'
    if not pending.exists():return
    tx=read(pending)
    check(tx.pop('commit'),digest(tx),'prepared checkpoint')
    packet_ok(tx)
    check(tx['job'],job_sha,'training specification')
    name=tx['name']
    age=tx['age']
    if name not in (f'state-{age}','state-rolling-0','state-rolling-1'):raise ValueError(name)
    state=path/(name+'.pt')
    tmp=path/'prepared-r41.pt'
    if tmp.exists():
        check(checksum(tmp),tx['sha'],'pending training state')
        if name==f'state-{age}' and state.exists():check(checksum(state),tx['sha'],'previous endpoint')
        tmp.replace(state)
        sync(path)
    check(checksum(state),tx['sha'],'training state')
    hook('state')
    part=tx['interval']
    check(part['age'],age,'end of timing')
    segment=path/'segments'/f'{age}.json'
    put(segment,part)
    # Rolling markers can be replaced. Retain every committed interval.
    put(path/'interval-proof'/f'{age}.json',dict(age=age,job=job_sha,
        state=tx['sha'],segment=checksum(segment),log=tx['log']))
    hook('interval')
    # Commit the whole append as an atomic replacement. Never count an
    # interrupted attempt twice, even if the journal itself is still present.
    log=path/'updates.jsonl'
    prior=log.read_bytes() if log.exists() else b''
    if digest(prior.hex())==tx['previous_log']:
        blob=prior+tx['append'].encode()
        safe_write(log,lambda f:f.write(blob),replace=True)
    check(checksum(log),tx['log'],'update stream')
    hook('log')
    save(path/'progress.json',part,replace=True)
    hook('progress')
    save(state.with_suffix('.json'),dict(age=age,sha=tx['sha'],semantics=tx['semantics'],
         writer=tx['writer'],segment=checksum(segment),log=tx['log'],job=job_sha),replace=True)
    sync(path)
    hook('marker')
    pending.unlink()
    sync(path)

def commit(path,name,age,job_sha,write_state,history,origin,started,clock=time.monotonic,hook=lambda _:None):
    import hashlib
    if (path/'pending-r41.json').exists():raise RuntimeError('recover before advancing')
    tmp=path/'prepared-r41.pt'
    safe_write(tmp,write_state,replace=True)
    hook('staged')
    log=path/'updates.jsonl'
    prior=log.read_bytes() if log.exists() else b''
    append=''.join(json.dumps(r,allow_nan=False)+'\n' for r in history)
    if origin:
        head=next(q for q in map(read,path.glob('state-*.json')) if q['age']==origin)
        verify(path,head,job_sha)
    elif prior:raise ValueError('unowned training log')
    if not history or history[-1]['age']!=age or history[0]['age']<=origin:
        raise ValueError('noncontiguous update stream')
    parts=dict(age=age,started_age=origin,increment=age-origin,seconds=clock()-started,
               packet_bytes=tmp.stat().st_size,optimizer_seconds=sum(r['optimizer_seconds'] for r in history))
    tx=dict(name=name,job=job_sha,age=age,semantics=semantics(),writer=writer(),sha=checksum(tmp),
            interval=parts,append=append,previous_log=digest(prior.hex()),
            log=hashlib.sha256(prior+append.encode()).hexdigest())
    put(path/'pending-r41.json',dict(**tx,commit=digest(tx)))
    hook('journal')
    recover(path,job_sha,hook)

def span(path,age,job_sha=None):
    marker=path/'interval-proof'/f'{age}.json'
    if marker.exists():
        proof=read(marker)
        check(proof['age'],age,'interval age')
        if job_sha:check(proof['job'],job_sha,'interval specification')
        check(checksum(path/'segments'/f'{age}.json'),proof['segment'],'interval checksum')
        return proof
    for k in (f'state-{age}','state-rolling-0','state-rolling-1'):
        p=path/(k+'.json')
        if p.exists():
            v=read(p)
            if v['age']==age and 'segment' in v:
                packet_ok(v)
                if job_sha:check(v['job'],job_sha,'interval job')
                check(checksum(path/'segments'/f'{age}.json'),v['segment'],'committed interval')
                return v
    return None

def verify(path,sidecar,job_sha=None,stride=None):
    """Legacy gaps can use only exact saved spans. Never invent worker time."""
    packet_ok(sidecar)
    age=sidecar['age']
    log=path/'updates.jsonl'
    if 'log' in sidecar:
        check(checksum(log),sidecar['log'],'committed update stream')
        if job_sha:check(sidecar['job'],job_sha,'committed job')
        proof=span(path,age,job_sha)
        if proof and 'state' in proof:
            check((proof['state'],proof['log']),(sidecar['sha'],sidecar['log']),'cost and state')
    elif 'writer' in sidecar:raise ValueError('missing committed update stream')
    if stride or log.exists():
        if stride and 'log' not in sidecar:
            ages=[json.loads(t)['age'] for t in log.read_bytes().splitlines()]
            check(ages,list(range(stride,age+1,stride)),'legacy training ages')
        else:
            check(json.loads(log.read_bytes().splitlines()[-1])['age'],age,'committed log age')
    segment=path/'segments'/f'{age}.json'
    if 'segment' in sidecar:
        check(checksum(segment),sidecar['segment'],'committed cost')
    elif not segment.exists():
        progress=path/'progress.json'
        part=read(progress) if progress.exists() else {}
        if part.get('age')==age and part['increment']==age-part['started_age']:
            put(segment,part)
        else:
            # The receipt stays intact. Only the missing cost is flagged.
            put(path/'unknown-time'/f'{age}.json',dict(age=age,state=sidecar['sha'],seconds=None))
