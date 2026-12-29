"""One bounded observation. Only the output directory is writable."""
import fcntl
import json
import os
from pathlib import Path
import sys
import resource
import time

from . import accuracy, capacity, forecast, observe, publication, signals, view
from .publication import append, replace
from .follow import TALK
from .diagnostic import reviewed, verified


def payload(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def update_panel(s,cache,history):
    from .diagnostic import acknowledged
    p = s['after']
    p['acknowledged']=acknowledged(p,s['now'],cache)
    if verified(p) and not p.get('panel_gate_issue'):
        record=cache.get('panel_gate',{})
        if record.get('drain')!=p['drain']:
            record=cache['panel_gate']=dict(drain=p['drain'],at=p.get('published_at') or p['refresh'])
        p['checked_at']=record['at']
    elif reviewed(p) and cache.get('panel_gate',{}).get('drain')==p['drain']:
        p['prior_page_at']=cache['panel_gate']['at']

def refresh(src,out,now):
    # Reconcile even when the previous invocation finished the pointer swap
    # but died before the corresponding public history append.
    publication.recover(out)
    cache = observe.load(out/'cache.json',{})
    history = observe.lines(out/'forecast.jsonl',16*observe.MiB)
    issue=f'eta-v3.2-{int(now//300)}'
    if history and (now-history[-1]['at']<60 or history[-1].get('issue_id')==issue):
        return
    s,rows = observe.read_inputs(src,cache,now)
    history=[r for r in history if r.get('issued_at',r['at'])<=now]
    samples=observe.lines(out/'capacity-samples.jsonl',6*observe.MiB)
    capacity.prepare(s,samples,cache,history)
    # Reject a conflicting guard before admitting new report evidence.
    s['after']['panel_gate_issue']=signals.delivery(s,panel=True) or s['after'].get('panel_gate_issue')
    update_panel(s,cache,history)
    scores = accuracy.backtest(rows,history)
    row = forecast.report(s,rows,history,scores)
    row['telemetry']['diagnostic_at'] = s['after']['endpoint'].get('at',0)
    row['issue_id']=issue
    # Current evidence can disqualify a prior observation immediately. It
    # cannot create a retrospective prediction at the present tick.
    evidence=dict(row,at=now,issued_at=now,projected={},stages=[
        r for r in row['stages'] if r['state'] in ('disputed','complete')])
    if evidence['stages']:
        history_for_scores=history+[evidence]
        scores['milestones']=accuracy._milestones(history_for_scores)
    else:
        history_for_scores=history
    scores['concurrent']=accuracy.concurrent(history_for_scores,samples,now,rows)
    row['telemetry']['cpu_seconds'] = time.process_time()
    row['issued_at']=time.time()
    md,html = view.markdown(row,scores),view.html_page(row,history,scores)
    publication.publish(out,row,md,html,scores,cache,dict(at=now,state='ok',
        cpu_seconds=time.process_time(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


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


def lockfile(out):
    return os.fdopen(os.open(out/'.observer.lock',os.O_NOFOLLOW|os.O_WRONLY|os.O_CREAT,0o600),'a')


def main(fixture=False, sample_only=False):
    src,out = Path('/input'),Path('/output')
    now = time.time()
    if not fixture and now > TALK+600:
        return
    if not all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (Path('/'),src,Path('/tool'))):
        raise RuntimeError('Read-only sandbox required')
    sys.addaudithook(restricted)
    with lockfile(out) as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            publication.recover(out)
            reading=capacity.sample(src)
            append(out/'capacity-samples.jsonl',reading)
            if not sample_only:
                refresh(src,out,time.time())
            else:
                replace(out/'sampler-health.json',payload(dict(at=reading['at'],state='ok',cpu_seconds=time.process_time(),
                                              max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError,IndexError) as exc:
            # A missing or torn signal cannot erase a previously issued forecast.
            if sample_only:
                replace(out/'sampler-health.json',payload(dict(at=now,state='stale',reason=type(exc).__name__)))
            else:
                publication.stale(out,now,type(exc).__name__)
            print('Observation skipped. Prior output retained.', type(exc).__name__, file=sys.stderr)
            raise SystemExit(1)


def convert(action):
    """Offline observer-only handoff. Both timers must already be inactive."""
    out=Path('/output')
    if not os.statvfs('/').f_flag & os.ST_RDONLY:
        raise RuntimeError('Read-only sandbox required')
    sys.addaudithook(restricted)
    with lockfile(out) as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        publication.recover(out)
        # Migrate only an intact baseline, even if a 3.1.3 write fault left
        # the old views ahead of its issued history.
        history=observe.lines(out/'forecast.jsonl')
        latest=observe.load(out/'latest.json')
        if not history or latest!=history[-1]:
            raise ValueError('Cannot transfer a torn observer snapshot')
        if action=='migrate':
            scores=observe.load(out/'accuracy.json')
            cache=observe.load(out/'cache.json')
            health=observe.load(out/'health.json')
            if not scores or not cache or health.get('state')!='ok' or health['at']!=latest['at']:
                raise ValueError('Inconsistent health, cache or scores')
            if not (out/'latest.json').is_symlink():
                # Legacy health is written last. A newer view is a partial
                # legacy tick even if latest.json still matches the log.
                health_ns=(out/'health.json').stat().st_mtime_ns
                if any((out/name).stat().st_mtime_ns>health_ns
                       for name in ('index.html','STATUS.md','cache.json','latest.json','accuracy.json')):
                    raise ValueError('Partial legacy dashboard')
            publication.migrate(out)
        elif action=='rollback':
            publication.rollback(out)
        else:
            raise ValueError('Unknown conversion')
