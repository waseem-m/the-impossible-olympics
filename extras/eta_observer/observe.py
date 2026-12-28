"""Passive sensors. Only small status, schedule and training timing records.

Production receipts are checked by *name* as an estimate of remaining work.
They cannot establish acceptance, authority, eligibility or publication.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from .graph import CORE, END, PARENTS, RATES, SEEDS, START, STUDIES, TIMES, grid

MiB = 1 << 20
VERSION = 'scientific-correction-v2'


def load(path, default=None, limit=2*MiB):
    if path.suffix != '.json' or path.is_symlink():
        raise ValueError('Unexpected input type')
    try:
        if path.stat().st_size > limit:
            raise ValueError(f'Oversized input {path.name}')
        with path.open('rb') as f:
            return json.loads(f.read(limit+1))
    except FileNotFoundError:
        return default


def lines(path, limit=8*MiB):
    """Read a bounded tail. An in-progress append is not a snapshot."""
    if path.suffix != '.jsonl' or path.is_symlink():
        raise ValueError('Unexpected history')
    try:
        with path.open('rb') as f:
            length = f.seek(0, 2)
            f.seek(max(length-limit, 0))
            if length > limit:
                f.readline(65536)
            return [json.loads(line) for line in f.read(limit).split(b'\n')[:-1] if line and not line.endswith(b'\t#interrupted')]
    except FileNotFoundError:
        return []


def stamp(path):
    try:
        return path.lstat().st_mtime
    except FileNotFoundError:
        return 0


def lineage(base, cache):
    path = base/'lineage.json'
    if stamp(path) != cache.get('lineage_at'):
        book = load(path)
        runs = book['runs']
        if book['summary']['decisions'] != CORE or len(runs) != 216:
            raise ValueError('Different campaign registration')
        for name in runs:
            if '..' in name or not re.fullmatch(r'[a-zA-Z0-9_.+/-]+',name) or name.startswith('/'):
                raise ValueError('Unexpected career')
        cache['runs'] = {k:{a:r[a] for a in ('kind','rank','requires','ages')} for k,r in runs.items()}
        cache['lineage_at'] = stamp(path)
    return cache['runs']


def access_paths():
    # This small registered set is complete. Only numeric JSON marker *names*
    # are relevant. Never open recovery files or touch their contents.
    for seed in (193611,193612):
        for arm in ('whole','mixed','competence'):
            yield f'hurdle-access-v4/donor/{seed}-{arm}', 6291456
        for tag in ('self','borrowed'):
            yield f'self-starts/{tag}/{seed}-mixed',3145728
        for arm in ('whole','mixed'):
            yield f'academy-access/donor/{seed+100}-{arm}',1572864


def access_progress(base):
    out = []
    for rel, budget in access_paths():
        path = base/'ancestry/access'/rel
        if stamp(path/'done.json'):
            out.append(0)
            continue
        current = 0
        try:
            with os.scandir(path/'recover') as items:
                for i, ent in enumerate(items):
                    if i >= 512:
                        raise ValueError('Unexpected recovery inventory')
                    if ent.name.endswith('.json') and ent.name[:-5].isdecimal():
                        current = max(current,int(ent.name[:-5]))
        except FileNotFoundError:
            pass
        if current > budget:
            raise ValueError('Invalid access age')
        out.append(budget-current)
    return out


def read_training(s, base, cache, now):
    """Refresh only unfinished histories. Prefer deltas spanning multiple saves."""
    prior = lineage(base,cache)
    targets = {k:(base/'ancestry'/k, v['ages'][-1], v['kind']) for k,v in prior.items()}
    for part, name, width, points in grid(()):
        for seed in SEEDS:
            key = f'{name}/{seed}'
            targets[key] = base/'common/training'/key, points[-1], f'{part}-{width}'
    seen = cache.setdefault('seen', {})
    samples = defaultdict(list)
    for key,(p,limit,kind) in targets.items():
        ts,age = seen.get(key, (0,0))
        path = p/'progress.json'
        if age < limit and (latest := stamp(path)) > ts:
            r = load(path)
            updated = r['age']
            if not 0 <= updated <= limit or updated < age:
                raise ValueError('Receding or invalid training age')
            if key not in prior and updated <= START and kind.startswith('II-'):
                kind = ('Final-' if kind=='II-64' else 'I-') + kind.split('-')[1]
            # Short final writes must not keep a stale rate in the live sample.
            d,sec = r['increment'],r['seconds']
            if ts and 60 <= latest-ts <= 540 and updated > age and updated < limit:
                d,sec = updated-age,latest-ts
            if 0 <= now-latest < 900 and d>0 and sec>0 and 100 < d/sec < 5000:
                samples[kind].append((latest,d,sec))
            seen[key] = latest,updated
    recent = cache.setdefault('rate_samples', {})
    s['rates'] = {}
    s['scatter'] = []
    for kind, ref in RATES.items():
        group = recent.get(kind,[])+samples[kind]
        group = [q for q in group if now-q[0] <= 3600][-180:]
        recent[kind] = group
        if group:
            inc = sum(d for _,d,_ in group)
            sec = sum(t for _,_,t in group)
            # Two worker-hours of prior information, fading as peers accumulate.
            s['rates'][kind] = (inc + 7200*ref)/(sec+7200)
    s['prior'] = prior
    s['ages'] = {k:v[1] for k,v in seen.items()}
    s['access'] = remaining(s['snap'], 'reset')
    s['access_count'] = 14
    if s['access'] and s['snap']['done']['reset'][1]==56623104:
        s['access_left'] = access_progress(base)
    return s


def remaining(snapshot, name):
    done,total = snapshot['done'][name]
    if not 0 <= done <= total:
        raise ValueError('Invalid work count')
    return total-done


def timings(s, rows):
    snap = s['snap']
    times = {'measure':snap['empirical_task_seconds']['measure']}
    # The four reported medians are defaults until eight completions.
    for kind in ('confirm','validate','screen'):
        value = snap['empirical_task_seconds'][kind]
        if value != TIMES[kind]:
            times[kind] = value
    if snap['measurements'] >= 3:
        # One report per triple, plus four initial catalogue jobs.
        times['report'] = max(1, snap['worker_seconds'].get('report',0)/(snap['measurements']/3))
    # Contiguous worker durations divided by finished jobs, only when both
    # observations cover one registration. No inferring counts across a seal.
    if len(rows) > 10:
        earlier = rows[-11]
        for kind in ('confirm','measure'):
            if kind == 'confirm':
                groups = [v for v in snap['workload'] if snap['workload'][v]['sealed']
                          and earlier['workload'].get(v,{}).get('sealed')]
                if any(v['sealed'] and k not in groups for k,v in snap['workload'].items()):
                    continue
                n = sum(earlier['workload'][v]['blocks']-snap['workload'][v]['blocks'] for v in groups)
            else:
                n = snap['measurements']-earlier['measurements']
            if n>=24:
                delta = snap['worker_seconds'].get(kind,0)-earlier['worker_seconds'].get(kind,0)
                if .5 < delta/n/TIMES[kind] < 2:
                    times[kind] = (times.get(kind,TIMES[kind])+delta/n)/2
    s['throughput'] = {}
    for minutes in (15,30,60):
        prev = min(rows,key=lambda r: abs(snap['at']-r['at']-minutes*60))
        elapsed = snap['at']-prev['at']
        if elapsed>0 and abs(elapsed-minutes*60)<=185:
            s['throughput'][str(minutes)]=(snap['decisions']-prev['decisions'])/elapsed
    samples = []
    for i in range(len(rows)-1, 9, -5):
        old,new = rows[i-10],rows[i]
        seconds = lambda k:new['worker_seconds'].get(k,0)-old['worker_seconds'].get(k,0)
        work = sum(seconds(k) for k in ('access','fit','prior'))
        made = new['decisions']-old['decisions']
        if 1300 < new['at']-old['at'] < 2400 and work > 3600 and made > 0:
            samples.append((made/work,work,seconds('access'),seconds('prior')))
    # Recent worker-second ratios, never extrapolate aggregate idle time as speed.
    for kind,col in [('access',2),('wide',3)]:
        peers = [q for q in samples[:5] if q[col] > .85*q[1]]
        if peers and (kind == 'access' or s['wide_only']):
            s['rates'][kind] = median(p[0] for p in peers)
    if len(rows)>10 and s['access']:
        first=rows[-11]
        spent=snap['worker_seconds'].get('access',0)-first['worker_seconds'].get('access',0)
        decisions=remaining(first,'reset')-s['access']
        if spent>1800 and 200 < decisions/spent < 3000:
            s['rates']['access']=decisions/spent
    vals = [q[0] for q in samples[:18]]
    if vals:
        mid = median(vals)
        s['scatter'] = [max(.75,min(1.32,mid/x)) for x in vals]
    s['times'] = times


def signature(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def native(module, root, cache, seen):
    path = root/'native'/(module+'.json')
    if not stamp(path):
        races,cost = (104536,.25) if module=='earlier' else (5904,.39)
        return [(cost*96, races//96),(cost*(races%96),int(bool(races%96)))]
    if module not in cache:
        entries = {}
        for g in load(path,limit=12*MiB)['design'].values():
            meta = {k:v for k,v in g.items() if k not in ('entries','seal')}
            # The existing SD development score is reused and still checked.
            unit = (0.9 if g.get('sport')=='running' else .41)*g['count']
            if g['mode']=='sd' and g['split']=='dev':
                unit = 1
            for v in g['entries'].values():
                entries['native/'+signature([meta,v])] = unit
        cache[module] = entries
    return list(Counter(v for k,v in cache[module].items() if not seen(k)).items())


def workload(s, local, root, cache):
    common = root/'common'
    done = {}
    accepted = cache.setdefault('receipt_times',{})
    def seen(task):
        # Bound probes by registered identities. No receipt bodies, DBs or recursive scans.
        h = sha256(task.encode()).hexdigest()
        if h not in accepted:
            at = stamp(local/'receipts'/(h+'.json'))
            if not at:
                return False
            accepted[h] = at
        done[task] = accepted[h]
        return True

    for key in ('roster','nominate','spacing/complete','spacing/route-0','final-routing',
                'earlier','legacy-finals','tier-layout','verified/legacy-finals','verified/earlier',
                'decide/I','review/package','view/spacing'):
        seen(key)
    for stage in STUDIES:
        for prefix in ('seal','complete','publication','catalogue'):
            seen(prefix+'/'+stage)
    route = load(common/'extension.json')
    s['route'] = None if route is None else tuple(route['extend'])
    for part,name,w,points in grid(s['route'] or ()):
        for a in points:
            if any(s['ages'].get(f'{name}/{seed}',0) >= a for seed in SEEDS):
                for seed in SEEDS:
                    seen(f'measure/{name}-{seed}-{a}')
                seen(f'curve/{name}/{a}')
    s['blocks'] = {}
    for stage in STUDIES:
        packet = s['snap']['workload'][stage]
        if packet['sealed']:
            s['blocks'][stage] = packet['blocks']
    # Projected screen size is known from the historical registry. Nomination is adaptive.
    ids = load(common/'archive.json')
    vals = load(common/'validation.json')
    s['screen'] = 0 if 'nominate' in done else (1765 if ids is None else
        sum(not seen('screen/'+i) for i in ids))
    s['validation'] = (332 if vals is None else
        sum(not seen('validate/'+i) for i in set(vals).intersection(ids or [])))
    s['nominated'] = vals is not None
    block = int('spacing/route-0' in done)
    s['gap'] = 0 if 'spacing/complete' in done else sum(
        not seen(f'spacing/{block}/{i}/{j}') for i in ('Living','Fast','Living2','Geometry','Grad')
        for j in range(0,24,6))
    s['native'] = {k:[] if 'verified/'+k in done else native(k,root,cache,seen)
                   for k in ('legacy-finals','earlier')}
    s['tier'] = sum(not seen('tier-score/'+i) for i in ['0-parent']+
                    [f'{a}-{b}' for a in (74111,74112,74113)
                     for b in ('ordinary','randomized','adversarial')])
    s['events'] = {}
    for v in ('v1','v2'):
        phases = s['events'][v] = {}
        for split,n,default in [('dev',32,184),('validation',48,93),
                               ('independent',224,62 if v=='v1' else 124)]:
            key = f'events/{v}/{split}'
            if seen(key):
                phases[split] = (0,0)
                continue
            plan = load(root/'native/events'/v/(split+'.json'))
            count = default if not plan else sum(
                not seen(f'{key}/{g}/{race}/{i}') for race,groups in plan['choices'].items()
                for g,ids in groups.items() for i in ids)
            phases[split] = (n*(.62 if v=='v2' else .46),count)
    if 'review/package' in done and not (s['snap']['phase']=='mandatory studies verified' or s['authority'] or s['posted']):
        del done['review/package']
    s['done'] = done


def presentation(base, now):
    ex = base/'execution-v2'
    diag = base/'final-endpoint-diagnostic-v1'
    dashboard = load(base/'status.json',{})
    m = re.search(r'([0-9,]+) of 36,288 races committed',dashboard.get('supplement',''))
    drain = load(ex/'panel-drained.json',{})
    restored = load(ex/'arena-restored.json',{})
    peak = load(base/'refresh-cost.json',{}).get('peak_seconds',0)
    if not 0 <= peak < 86400:
        raise ValueError('Refresh cost')
    panel = load(ex/'status.json',{})
    endpoint = load(diag/'status.json',{})
    completed = int(m[1].replace(',','')) if m else None
    if completed is not None and (completed > 36288 or completed%16):
        raise ValueError('Unknown panel size')
    if not 0 <= endpoint.get('done',0) <= 528 or endpoint.get('total',528) != 528:
        raise ValueError('Unknown diagnostic count')
    return dict(panel=panel, monitor=load(ex/'monitor.json',{}).get('result',''),
                deferred=load(ex/'final-followups/status.json',{}).get('state','pending'),
                count=completed, cohorts=dashboard.get('blocks',{}).get('supplementary',0),
                refresh=dashboard.get('at',0), drain=drain.get('at'), restore=restored.get('at'),
                reason=restored.get('reason'), reserve=max(900,3*(math.ceil(peak)+30)),
                endpoint=endpoint, veto=any(stamp(p) for p in [ex/'terminal.json',ex/'protected-only']),
                withdrawn=any(stamp(diag/p) for p in ('withdrawn','protected-only')),
                retired=bool(stamp(ex/'retired.json')), qualified=bool(stamp(ex/'approved.json')), trial=bool(stamp(ex/'first-verified.json')),
                reports=[stamp(diag/'reports'/str(k)/'verified.json') for k in range(1,5)])


def read_inputs(source, cache, now):
    local = source/'rl-correction-local'
    root = local/VERSION
    snap = load(local/'status.json')
    grant = load(local/'grant.json')
    gates = load(local/'r41/status41.json')
    rows = lines(local/'forecast.jsonl')
    rows = [r for r in rows if r['at'] < snap['at']]+[snap]
    if snap['total'] != CORE or snap['version'] != VERSION or snap['learned_rivals_done']!=98304 or remaining(snap,'living'):
        raise ValueError('Unsupported registration or unobserved prerequisite')
    if any(a['at']>=b['at'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Legacy timeline order')
    if not rows or rows[-1]['at'] > now+5:
        raise ValueError('Invalid clock')
    s = dict(now=now,snap=snap,grant=grant,gates=gates,
             offline=bool(stamp(local/'hold')),posted=load(local/'posted.json',{}).get('time'),
             authority=bool(stamp(local/'release-authority.json')),
             intent=bool(stamp(local/'r41/publication-intent.json')),
             failure=load(local/'post-failure.json',{}))
    read_training(s,root,cache,now)
    s['wide_only'] = all(s['ages'].get(k,0)==v['ages'][-1]
                         for k,v in s['prior'].items() if v['kind'] != 'wide')
    timings(s,rows)
    workload(s,local,root,cache)
    s['after'] = presentation(source/'rl-presentation-local',now)
    return s, rows
