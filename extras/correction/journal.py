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
    if prior:check(json.loads(prior.splitlines()[-1])['age'],origin,'committed log age')
    parts=dict(age=age,started_age=origin,increment=age-origin,seconds=clock()-started,
               packet_bytes=tmp.stat().st_size,optimizer_seconds=sum(r['optimizer_seconds'] for r in history))
    tx=dict(name=name,job=job_sha,age=age,semantics=semantics(),writer=writer(),sha=checksum(tmp),
            interval=parts,append=append,previous_log=digest(prior.hex()),
            log=hashlib.sha256(prior+append.encode()).hexdigest())
    put(path/'pending-r41.json',dict(**tx,commit=digest(tx)))
    hook('journal')
    recover(path,job_sha,hook)

def verify(path,sidecar):
    """Legacy gaps can use only exact saved spans. Never invent worker time."""
    packet_ok(sidecar)
    age=sidecar['age']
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
