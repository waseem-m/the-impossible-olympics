"""One bounded observation. Only the output directory is writable."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from . import accuracy, forecast, observe, view
from .follow import TALK


def payload(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def replace(path, text):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(text)
    tmp.replace(path)


def append(path, row):
    # A killed write may leave a partial final record. Quarantine that fragment
    # with a delimiter and leave every previous byte intact.
    with path.open('a+b') as f:
        if f.tell():
            f.seek(-1,2)
            if f.read(1)!=b'\n':
                f.write(b'\t#interrupted\n')
        f.write((payload(row)+'\n').encode())


def update_panel(s,cache,history):
    p = s['after']
    if p['drain'] and p['cohorts']==12 and p['refresh']>=p['drain']:
        p['checked_at'] = cache.setdefault('panel_checked',p['refresh'])
    if p['endpoint'] and p['endpoint'].get('done') is None:
        # Reuse a count solely to project remaining work. Never report it as live.
        p['last_known_batches'] = next((v for row in reversed(history)
                if type(v := row.get('telemetry',{}).get('diagnostic_batches')) is int
                and 0 <= v <= 528), None)
    # Work seconds per batch from actual, steady progress. Count the first
    # batch once and avoid extrapolating gaps caused by a veto or handover.
    for dest, key, unit, slots, at in (
            ('panel_unit','panel',16,21,p['refresh']),
            ('diagnostic_unit','diagnostic_batches',1,8,p['endpoint'].get('at',0))):
        current = p['count'] if key=='panel' else p['endpoint'].get('done')
        if not current:
            continue
        for old in reversed(history[-12:]):
            prev = old.get('telemetry',{})
            before = prev.get(key)
            elapsed = at-prev.get('dashboard' if key=='panel' else 'diagnostic_at',0)
            if before and current-before>=unit*8 and 30<=elapsed<=1500:
                # Includes observed scheduling overhead and previous pauses.
                service = elapsed*slots*unit/(current-before)
                if 1<=service<=60:
                    p[dest] = service
                break


def refresh(src,out,now):
    cache = observe.load(out/'cache.json',{})
    history = observe.lines(out/'forecast.jsonl',16*observe.MiB)
    if history and now-history[-1]['at']<60:
        return
    s,rows = observe.read_inputs(src,cache,now)
    update_panel(s,cache,history)
    scores = accuracy.backtest(rows,history)
    row = forecast.report(s,rows,history,scores)
    row['telemetry']['diagnostic_at'] = s['after']['endpoint'].get('at',0)
    row['telemetry']['cpu_seconds'] = time.process_time()
    md,html = view.markdown(row,scores),view.html_page(row,history,scores)
    for path,body in [('STATUS.md',md),('index.html',html),('latest.json',payload(row)),
                      ('accuracy.json',payload(scores)),('cache.json',payload(cache))]:
        replace(out/path,body)
    append(out/'forecast.jsonl',row)
    replace(out/'health.json',payload(dict(at=now,state='ok',cpu_seconds=time.process_time())))


ACCESS_DIRECTORIES = {f'/input/rl-correction-local/{observe.VERSION}/ancestry/access/{rel}/recover'
                      for rel,_ in observe.access_paths()}


def restricted(event,args):
    if event == 'os.scandir' and str(args[0]) in ACCESS_DIRECTORIES:
        return
    if event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn','socket.__new__',
                 'sqlite3.connect','os.kill','os.fork','os.listdir','os.scandir'):
        raise PermissionError('Outside observer capability')
    if event=='open' and not isinstance(args[0],int):
        path = Path(os.fsdecode(args[0]))
        if '..' in path.parts:
            raise PermissionError('Invalid input path')
        if path.is_relative_to('/input'):
            if path.suffix not in ('.json','.jsonl') or args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT):
                raise PermissionError('Metadata only')


def main(fixture=False):
    src,out = Path('/input'),Path('/output')
    now = time.time()
    if not fixture and now > TALK+600:
        return
    if not all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (Path('/'),src,Path('/tool'))):
        raise RuntimeError('Read-only sandbox required')
    sys.addaudithook(restricted)
    with (out/'.observer.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            refresh(src,out,now)
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError,IndexError) as exc:
            # A missing or torn signal cannot erase a previously issued forecast.
            replace(out/'health.json',payload(dict(at=now,state='stale',reason=type(exc).__name__)))
            print('Observation skipped. Prior output retained.', type(exc).__name__, file=sys.stderr)
            raise SystemExit(1)
