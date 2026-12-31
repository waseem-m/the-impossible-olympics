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

from . import barriers, signals
from .graph import CORE, END, PARENTS, RATES, SEEDS, START, STUDIES, TIMES, grid

MiB = 1 << 20
VERSION = 'scientific-correction-v2'


def load(path, default=None, limit=2*MiB):
    if path.is_symlink():
        from .publication import resolve
        path=resolve(path)
    if path.suffix != '.json':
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
    """Only intervals from careers still advancing in the same phase are peers."""
    prior = lineage(base,cache)
    targets = {k:(base/'ancestry'/k, v['ages'][-1], v['kind']) for k,v in prior.items()}
    for part, name, width, points in grid(()):
        for seed in SEEDS:
            key = f'{name}/{seed}'
            targets[key] = base/'common/training'/key, points[-1], f'{part}-{width}'

    # Old (time, decisions, seconds) triples cannot establish active ownership.
    # Keep the independent age and receipt caches, discard only anonymous rates.
    cache.pop('rate_samples', None)
    peers = cache.setdefault('career_rates', {})
    seen = cache.setdefault('seen', {})
    active = {}

    def record(key, kind, ts, age, limit, previous, packet=None, phase_start=0):
        old_ts, old_age = previous
        if age <= phase_start or age >= limit or not 0 <= now-ts < 900:
            return
        past = peers.get(key, {})
        same_phase = past.get('kind') == kind and ts-old_ts < 900
        recent = past['samples'] if same_phase else []
        if ts>old_ts and age>old_age:
            d, sec = 0, 0
            if old_age>phase_start and 60 <= ts-old_ts <= 540:
                d, sec = age-old_age, ts-old_ts
            elif packet:
                d, sec = packet['increment'], packet['seconds'] or 0
            if 0 < d <= age-phase_start and sec>0 and 100 < d/sec < 5000:
                recent.append((ts,d,sec))
        recent = [q for q in recent if 0 <= now-q[0] < 3600][-12:]
        if recent:
            active[key] = dict(kind=kind, samples=recent)

    for key,(p,limit,kind) in targets.items():
        ts,age = previous = seen.get(key, (0,0))
        path = p/'progress.json'
        packet = None
        if age < limit and (latest := stamp(path)) > ts:
            packet = load(path)
            updated = packet['age']
            if not age <= updated <= limit:
                raise ValueError('Receding or invalid training age')
            seen[key] = ts,age = latest,updated
        # The same checkpoint directory can serve two distinct phases.
        # At START no rate from the first phase can price the second.
        start = 0
        if key not in prior and kind.startswith('II-'):
            if age <= START:
                kind = ('Final-' if kind=='II-64' else 'I-') + kind.split('-')[1]
                limit = START
            else:
                start = START
        record(key, kind, ts, age, limit, previous, packet, start)

    s['prior'] = prior
    s['ages'] = {k:v[1] for k,v in seen.items()}
    s['access'] = remaining(s['snap'], 'reset')
    s['access_count'] = 14
    if s['access'] and s['snap']['done']['reset'][1]==56623104:
        s['access_left'] = access_progress(base)
        markers = cache.setdefault('access_seen', {})
        for (rel,limit),left in zip(access_paths(),s['access_left'],strict=True):
            if 0 < left < limit:
                age = limit-left
                ts = stamp(base/'ancestry/access'/rel/'recover'/f'{age}.json')
                if ts:
                    record('access/'+rel,'access',ts,age,limit,markers.get(rel,(0,0)))
                    markers[rel] = ts,age

    cache['career_rates'] = active
    samples = defaultdict(list)
    for v in active.values():
        samples[v['kind']].extend(v['samples'])
    s['rates'], s['rate_sources'] = {}, {}
    residuals = defaultdict(list)
    for kind, group in samples.items():
        inc = sum(d for _,d,_ in group)
        sec = sum(t for _,_,t in group)
        # Two worker-hours of matching prior information, fading as peers accumulate.
        s['rates'][kind] = (inc + 7200*RATES[kind])/(sec+7200)
        s['rate_sources'][kind] = dict(careers=sum(v['kind']==kind for v in active.values()),
                                       intervals=len(group), latest=max(q[0] for q in group))
        # Resample shared five-minute buckets of within-workload variation.
        for ts,d,t in group:
            residuals[int(ts//300)].append((t, d*sec/inc))
    s['scatter'] = [max(.75,min(1.32,sum(t for t,_ in b)/sum(expected for _,expected in b)))
                    for _,b in sorted(residuals.items())]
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
    s['times'] = times


def signature(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def native(module, root, cache, seen):
    path = root/'native'/(module+'.json')
    if not stamp(path):
        races,cost = (104536,.25) if module=='earlier' else (5904,.39)
        return [(cost*96, races//96, False), (cost*(races%96), int(bool(races%96)), False)]
    index = cache.setdefault('native_tasks', {})
    if module not in index:
        entries = {}
        for g in load(path,limit=12*MiB)['design'].values():
            meta = {k:v for k,v in g.items() if k not in ('entries','seal')}
            # The existing SD development score is reused and still checked.
            unit = (0.9 if g.get('sport')=='running' else .41)*g['count']
            reuse = g['mode']=='sd' and g['split']=='dev'
            for v in g['entries'].values():
                entries['native/'+signature([meta,v])] = (1 if reuse else unit, reuse)
        index[module] = entries
    groups = Counter(tuple(v) for k,v in index[module].items() if not seen(k))
    return [(unit, count, reuse) for (unit, reuse), count in groups.items()]


def workload(s, local, root, cache):
    common = root/'common'
    done = {}
    accepted = cache.setdefault('receipt_times',{})
    previous = cache.setdefault('terminal_ids',{})
    bindings=s['receipt_ids']={}
    breaks=s['receipt_breaks']=[]
    def seen(task):
        # Bound probes by registered identities. No receipt bodies, DBs or recursive scans.
        h = sha256(task.encode()).hexdigest()
        path=local/'receipts'/(h+'.json')
        if task=='review/package' or task.startswith(('seal/','complete/','publication/','catalogue/','anchor/')):
            ident,at=signals.identity(path)
            bindings[task]=ident
            if previous.get(task) and previous[task]!=ident:
                breaks.append(task)
            previous[task]=ident
            accepted.pop(h,None)
            if not ident or at>s['now']:
                return False
            accepted[h]=at
        if h not in accepted:
            at = stamp(path)
            if not at:
                return False
            accepted[h] = at
        done[task] = accepted[h]
        return True

    for key in ('roster','nominate','spacing/complete','spacing/route-0','final-routing',
                'earlier','legacy-finals','tier-layout','verified/legacy-finals','verified/earlier',
                'decide/I','review/package','view/spacing','spacing/route-1','release-integration',
                'audit/historical','parents','view/anchors','anchor/Living','anchor/Fast',
                'anchor/Living2','anchor/Mix2','events/v1','events/v2'):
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
    # Only the existence of a finalized route matters. Never read its results.
    routed = bool(stamp(common/'route.json'))
    block = int('spacing/route-1' in done or ('spacing/route-0' in done and not routed))
    s['gap_block'] = block
    s['gap'] = 0 if routed or 'spacing/complete' in done else sum(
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
    s['package_receipt']=done.get('review/package')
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
    costs=load(base/'refresh-cost.json',{})
    peak = costs.get('peak_seconds',0)
    if not 0 <= peak < 86400:
        raise ValueError('Refresh cost')
    panel = load(ex/'status.json',{})
    endpoint = load(diag/'status.json',{})
    completed = int(m[1].replace(',','')) if m else None
    if completed is not None and (completed > 36288 or completed%16):
        raise ValueError('Unknown panel size')
    # The dispatcher emits a waiting status before opening the ledger, also
    # after restart. Null is neither a zero-count receipt nor a reset.
    batches = endpoint.get('done')
    waiting = endpoint.get('stage') == 'waiting' and batches is None
    invalid = bool(endpoint) and (endpoint.get('total',528) != 528 or
                (not waiting and (type(batches) is not int or not 0 <= batches <= 528)))
    if invalid:
        endpoint = dict(endpoint, done=None, reason='Invalid diagnostic counter')
    old=load(ex/'arena-hold.json',{})
    inactive=load(ex/'retired.json',{})
    last=costs.get('last_seconds',0)
    if not 0<=last<86400:
        raise ValueError('Invalid dashboard duration')
    reports=[signals.identity(diag/'reports'/str(k)/'verified.json') for k in range(1,5)]
    scope=signals.fingerprint(drain,restored) if drain and restored else None
    issue=None
    if drain and (not 0<drain.get('at',0)<=now or
                  (drain.get('registration') and drain['registration']!=panel.get('registration'))):
        issue='Invalid or inconsistent drainage'
    if drain and dashboard.get('blocks',{}).get('supplementary')==12 and (
            dashboard.get('supplement_release')!=drain.get('release')):
        issue='Dashboard and drainage release disagree'
    return dict(concurrent=inactive.get('mode')=='retired-residual-v1' and bool(stamp(ex/'transferred')),
                dashboard_seconds=last or 135, last_refresh_start=dashboard.get('at',0),
                **({'verified_at':dashboard['verified_at']} if 'verified_at' in dashboard else {}),status_mtime=stamp(base/'status.json'),
                restore_valid=not restored or bool(restored.get('stamp') and old.get('stamp')==restored['stamp']
                                   and old.get('at',now)<=drain.get('at',0)<=restored.get('at',0)<=now),
                review_at=stamp(diag/'authorization/review.json'),
                review_verified=0<stamp(diag/'authorization/review.json')<=now,
                trial_verified=bool(stamp(diag/'authorization/trial.json')),
                panel=panel, monitor=load(ex/'monitor.json',{}).get('result',''),
                deferred=load(ex/'final-followups/status.json',{}).get('state','pending'),
                count=completed, cohorts=dashboard.get('blocks',{}).get('supplementary',0),
                refresh=dashboard.get('at',0), drain=drain.get('at'), restore=restored.get('at'),
                reason=restored.get('reason'), reserve=max(900,3*(math.ceil(peak)+30)),
                endpoint=endpoint, invalid=invalid, scope=scope, panel_gate_issue=issue,
                dashboard_scope=dashboard.get('scope'), frozen_page=dashboard.get('frozen'),
                drain_release=drain.get('release'), panel_registration=panel.get('registration'),
                veto=any(stamp(p) for p in [ex/'terminal.json',ex/'protected-only']),
                withdrawn=any(stamp(diag/p) for p in ('withdrawn','protected-only')),
                retired=bool(stamp(ex/'retired.json')), qualified=bool(stamp(ex/'approved.json')), trial=bool(stamp(ex/'first-verified.json')),
                report_ids=[v[0] for v in reports], reports=[v[1] for v in reports])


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
    # Only compare local release metadata. Scientific proof validation and
    # granting permission remain exclusively with the campaign guard.
    intent=load(local/'r41/publication-intent.json')
    auth=load(local/'release-authority.json')
    matching=bool(isinstance(auth,dict) and isinstance(intent,dict) and
                  all(intent.get(k) and auth.get(k)==intent[k] for k in ('build','branch','head'))
                  and re.fullmatch('[a-f0-9]{64}',str(auth.get('proof',''))))
    s = dict(now=now,snap=snap,grant=grant,gates=gates,
             offline=bool(stamp(local/'hold')),posted=load(local/'posted.json',{}).get('time'),
             authority=matching, authority_mismatch=auth is not None and not matching,
             intent=signals.registration(intent),
             local_mismatch=auth is not None and not (isinstance(auth,dict) and
                 signals.registration(intent) and auth.get('build')==intent['build'] and
                 re.fullmatch('[a-f0-9]{64}',str(auth.get('proof','')))),
             accepted=cache.setdefault('accepted',{}),timing_cache=cache.setdefault('timing',{}),
             failure=load(local/'post-failure.json',{}))
    s['local_authority']=auth is not None and not s['local_mismatch']
    read_training(s,root,cache,now)
    timings(s,rows)
    workload(s,local,root,cache)
    s['barriers']=barriers.infer(s,rows)
    s['barriers'].update(barriers.closeout(s,rows))
    if 'review/package' in s['barriers']:
        cache['package_proxy']=s['barriers']['review/package']['seconds']
    elif s.get('package_receipt'):
        s['package_cost']=dict(projected=cache.get('package_proxy'),
                               attempts=snap['worker_seconds'].get('report-end'))
    p=s['after'] = presentation(source/'rl-presentation-local',now)
    release=p.get('drain_release')
    if release and (not isinstance(auth,dict) or any(auth.get(k)!=release.get(k) for k in ('proof','build'))
                    or release.get('delivery')!=gates.get('delivery')):
        p['panel_gate_issue']='Drainage identity conflicts with release or delivery'
    if s['posted'] and not (0<s['posted']<=now):
        s.update(posted=None,posted_issue='Invalid publication timestamp')
    return s, rows
