"""Offline model of the December replication. No queue or execution API."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import product
from math import ceil, isfinite

BASE = 1_572_864
START = 8 * BASE
END = 2 * START
FIRST = (BASE//4, BASE//2, 3*BASE//4, BASE, 2*BASE, 4*BASE, START)
DEEP = tuple(range(START + BASE, END + 1, BASE))
SEEDS = (209101, 209102, 209103)
PARENTS = ('Fast', 'Living2', 'Mix2')
STUDIES = ('Final', 'I', 'II', 'III')
WIDE = (('Fast', 128), ('Living2', 128), ('Mix2', 128), ('Mix2', 256))
ROUTES = ((), *WIDE)
ORIGINAL = tuple(f'{p}-{a}-speed{b}-gae0.995-kl0'
                 for p, a in product(PARENTS, 'BC')
                 for b in (('0.1', '0.25', '0.5') if (p, a) == ('Fast', 'B') else ('0.1',)))
NAMES = {'Final': 'Final Robustness', 'I': 'Critic I', 'II': 'Critic II', 'III': 'Critic III'}
# Provisional corrected rosters include qualified fallbacks and historical comparators.
ROSTERS = dict(zip(STUDIES, (64, 100, 140, 178)))
RATES = {'Final-64': 1319, 'I-128': 1122, 'I-256': 963, 'II-64': 1327,
         'II-128': 1238, 'II-256': 1049, 'III-256': 1143, 'sd': 1100,
         'follow': 1050, 'geometry': 1100, 'wide': 1080, 'access': 1080}
TIMES = {'screen': 73, 'validate': 185, 'measure': 280.65, 'confirm': 195,
         'report': 11, 'catalogue': 285, 'branch-gap': 55, 'legacy-test': 208}
CORE = 1_977_764_736
CRITICS = 45 * START


def career(parent, width):
    arm = 'B' if parent == 'Fast' else 'C'
    return f'{parent}-{arm}-speed0.1-gae0.995-kl0' if width == 64 else f'{parent}-w{width}'


def grid(route):
    """Yield owners in dependency order. Deep points have exactly one owner."""
    if route not in ROUTES:
        raise ValueError('Unknown extension')
    for name in ORIGINAL:
        yield 'Final', name, 64, FIRST
    for p, w in WIDE:
        yield 'I', career(p, w), w, FIRST
    for p, w in (*[(p, 64) for p in PARENTS], *WIDE):
        extra = route and p == route[0] and w in (64, route[1])
        yield 'depth' if extra else 'II', career(p, w), w, DEEP
    for p in PARENTS[:2]:
        yield 'III', career(p, 256), 256, FIRST + DEEP


@dataclass(frozen=True)
class Job:
    key: str
    rank: int
    seconds: float
    deps: tuple
    count: int
    source: str
    training: int = 0
    rate_key: str = ''


def load_effects(samples):
    """Rate multipliers by workload and CPU occupancy, relative to its own mean.

    Samples are contemporaneous (stage-width key, mean occupied slots, decisions
    per training worker-second[, seconds]). A single busy snapshot or variation
    across dissimilar workloads cannot identify a within-workload response.
    """
    groups = defaultdict(list)
    for key, busy, speed, *weight in samples:
        w = weight[0] if weight else 1.
        if 0 < busy <= 21 and 100 < speed < 5000 and 0 < w <= 3600:
            groups[key].append((busy, speed, w))
    result = {}
    for key, pairs in groups.items():
        low, high = min(pairs)[0], max(pairs)[0]
        if len(pairs) < 4 or high-low < 3:
            continue
        weight = sum(w for x,y,w in pairs)
        mx = sum(x*w for x,y,w in pairs)/weight
        my = sum(y*w for x,y,w in pairs)/weight
        # Ridge equivalent to two slots of sampling noise. Bound the change
        # to 20% and interpolate only on the observed occupancy support.
        cov = sum(w*(x-mx)*(y-my) for x,y,w in pairs)
        slope = cov / (sum(w*(x-mx)**2 for x,y,w in pairs) + 4*weight) / my
        result[key] = tuple(max(.8,min(1.2,1+slope*(min(high,max(low,n))-mx)))
                            for n in range(22))
    return result


def _interval(profile, start, end, free):
    """Coalesce adjacent identical intervals to keep the trace small."""
    if end <= start:
        return
    if profile and profile[-1][2] == free:
        start = profile.pop()[0]
    profile.append((start,end,free))


def _projected(rows):
    """Sparse optional worker intervals relative to forecast issue. Gaps are idle."""
    until = 0
    for start,stop,n in rows:
        if not (until <= start < stop and isfinite(stop) and 0 <= n <= 21):
            raise ValueError('Invalid projected occupancy')
        if start > until:
            yield start,0
        yield stop,n
        until = stop
    yield float('inf'),0


def run(jobs, slots, speeds=None, scale=1., assumed=1., *, profile=False, occupancy=None):
    """List scheduling with a worker heap, FIFO ties and no speculative prerelease."""
    if type(slots) is not int or not 1 <= slots <= 21:
        raise ValueError('No valid capacity')
    occupancy = occupancy or {}
    effects = load_effects(occupancy.get('samples',()))
    background = _projected(occupancy.get('background',()))
    until = workers = 0
    trace = []
    waiting, duration, count = [], [], []
    children = defaultdict(list)
    ready, active, ends = [], [], {}
    costs = defaultdict(float)
    speeds = speeds or {}
    for i, job in enumerate(jobs):
        waiting.append(len(job.deps))
        for dep in job.deps:
            children[dep].append(i)
        if not job.deps:
            heappush(ready, (job.rank, i))
        t = job.seconds * (speeds.get(job.source, 1.) if job.training else scale)
        if job.source == 'Provisional':
            t *= assumed
        duration.append(t)
        count.append(job.count)
        costs[job.source] += t * job.count
    # An empty barrier (e.g. a stage already completed) consumes no slot.
    now = last_train = first_quarter = first_half_hour = 0.
    def release(i):
        key = jobs[i].key
        ends[key] = now
        for j in children[key]:
            waiting[j] -= 1
            if not waiting[j]:
                heappush(ready, (jobs[j].rank, j))
    issued = count.copy()
    while ready or active:
        while ready and (len(active) < slots or not count[ready[0][1]]):
            _, i = ready[0]
            if not count[i]:
                heappop(ready)
                release(i)
                continue
            heappush(active, (now + duration[i], i))
            if jobs[i].training and now<1800 and not (profile or effects):
                first_half_hour += jobs[i].training * min(1,(1800-now)/duration[i])
            issued[i] -= 1
            if not issued[i]:
                heappop(ready)
        if active:
            end = active[0][0]
            if profile or effects:
                # Only fits, measurements, curve reports and confirmation
                # batches allow shared use under the deployed residual policy.
                free = slots-len(active) if slots == 21 else 0
                fits = []
                for due, i in active:
                    job = jobs[i]
                    if job.training:
                        fits.append((due,i))
                    if not job.key.startswith(('fit/','measure/','curve/','panels/')):
                        free = 0
                if fits and effects:
                    # Independent optional forecast from the first pass.
                    # Never delay a protected start for an optional worker.
                    while until <= now:
                        until, workers = next(background)
                    end = until
                    load = round(len(active) + min(workers,free) + 21-slots)
                    multipliers = {}
                    for due,i in active:
                        job = jobs[i]
                        effect = effects.get(job.rate_key) if job.source=='Recent training' else None
                        speed = effect[load] if effect else 1.
                        multipliers[i] = speed
                        end = min(end, now+(due-now)/speed if speed!=1 else due)
                else:
                    multipliers = {}
                # The production dispatcher reserves one slot per fit near its
                # next measurement. Split here even without a job completion.
                transitions = []
                for due,i in fits:
                    rate = jobs[i].training/duration[i]
                    speed = multipliers.get(i,1.)
                    near = now+(due-now-327680/rate)/speed
                    if near <= now:
                        free = max(0,free-1)
                    elif near < end:
                        transitions.append(near)
                    first_quarter += max(0,min(end,900)-now)*rate*speed
                    first_half_hour += max(0,min(end,1800)-now)*rate*speed
                    costs[jobs[i].source] += (end-now)*(1-speed)
                if profile:
                    left = now
                    for near in sorted(transitions):
                        _interval(trace,left,near,free)
                        left,free = near,max(0,free-1)
                    _interval(trace,left,end,free)
                if multipliers:
                    # Heap times represent remaining work at baseline speed.
                    # Re-price only running jobs as occupancy changes.
                    for n,(due,i) in enumerate(active):
                        speed = multipliers[i]
                        if speed != 1:
                            delta = due-now-(end-now)*speed
                            active[n] = (end if delta < 1e-8 else end+delta,i)
                    heapify(active)
            now = end
            while active and active[0][0] == now:
                _, i = heappop(active)
                count[i] -= 1
                if jobs[i].training:
                    last_train = now
                if not count[i]:
                    release(i)
    if len(ends) != len(jobs):
        raise ValueError('Duplicate job, missing prerequisite or cycle')
    ends['training'] = last_train
    ends['short_rate'] = first_half_hour/1800
    if profile:
        ends['profile'] = trace
        ends['train_15'] = first_quarter/900
    return ends, costs


def residual(record, point='seconds', factor=1.):
    """Remaining service, including the unreceipted tail and a possible retry."""
    total = record[point] * factor
    elapsed = 0 if point == 'high' and record.get('fresh_attempt') else record['elapsed']
    return max(1., .1*total, total-elapsed)


def build(s, route, roster_factor=1.):
    """Construct only remaining work. Measured completion always wins over priors."""
    jobs = []
    done = s['done']
    def add(key, rank, deps=(), sec=0, count=1, kind=None, train=0, rate=None, credit=0):
        if key in done or not count or (not sec and not train and not kind):
            jobs.append(Job(key, 0, 0, () if key in done else tuple(deps), 0, 'Complete'))
            return key
        if train:
            duration = train / s['rates'].get(rate, RATES[rate])
            src = 'Recent training' if rate in s['rates'] else 'Historical training'
        else:
            duration = s['times'].get(kind, TIMES.get(kind, sec))
            if credit:
                duration = max(1.,duration-credit)
            src = 'Measured evaluation' if kind in s['times'] else 'Provisional'
        if duration <= 0:
            raise ValueError(key)
        jobs.append(Job(key, rank, duration, tuple(deps), count, src, train, rate or ''))
        return key

    upstream, main, parents = [], [], []
    refs = {'sd/living-randomized/k0.000000-lr0.50/208041': START,
            'sd/living-randomized/k0.000000-lr1.00/208042': 4*BASE}
    for name, row in s['prior'].items():
        prev = [d for d in row['requires'] if d.startswith('prior/')]
        age = s['ages'].get(name, 0)
        for point in row['ages']:
            key = f'prior/{name}/{point}'
            if age < point:
                add(key, row['rank'], prev, train=point-age, rate=row['kind'])
                age = point
            else:
                add(key, 0)
            if refs.get(name) == point:
                parents.append(key)
            prev = [key]
        upstream.append(key)
        if row['kind'] != 'follow' or 'prior-policy-kl' in name:
            main.append(key)
    add('upstream', 0, upstream)
    access = s['access']
    n = min(s['access_count'], max(1, ceil(access / 6291456)))
    if 'access_left' in s:
        tasks = [add(f'reset/{i}',39,train=left,rate='access')
                 for i,left in enumerate(s['access_left'])]
        add('reset',0,tasks)
    else:
        add('reset',39,count=n,train=access/n,rate='access')
    # The supported snapshot has already passed the Tier and bank prerequisites.
    add('parents', 2, parents, sec=45)
    add('release-integration', 0)
    add('audit/historical', 17, ['release-integration'], sec=17)
    anchors = [add('anchor/'+p, 12, ['parents'], kind='catalogue') for p in ('Living', *PARENTS)]
    add('view/anchors', 17, anchors, sec=45)
    add('roster', 6, ['parents', *main], sec=60)
    add('earlier', 41, ['roster','upstream'], sec=60)
    add('legacy-finals', 48, ['reset'], sec=10)
    aux = []
    for module in ('earlier','legacy-finals'):
        work = []
        for k,(unit, count, reuse) in enumerate(s['native'][module]):
            # Only the reused SD development tasks (one second) require screens.
            # Group their per-entrant prerequisites into one conservative barrier.
            needs = [module, 'screens'] if reuse else [module]
            work.append(add(f'{module}/{k}', 46, needs, sec=unit, count=count))
        if module == 'legacy-finals':
            add('tier-layout', 42, [module], sec=248)
            work.append(add('tier-score', 43, ['tier-layout'], count=s['tier'], kind='legacy-test'))
        aux.append(add('verified/'+module, 32, [module,*work], sec=100))
    for version, phases in s['events'].items():
        last = add('events/'+version, 37, ['earlier'], sec=45)
        for phase, (unit, count) in phases.items():
            key = f'events/{version}/{phase}'
            tasks = add(key+'/jobs', 51, [last], sec=unit, count=count)
            last = add(key, 34, [tasks], sec=45)
        aux.append(last)
    add('native', 0, aux)
    add('screens', 19, ['roster'], count=s['screen'], kind='screen')
    second = s.get('gap_block', 0)
    add('spacing', 18, ['roster'], count=0 if second else s['gap'], kind='branch-gap')
    route_task = add('spacing/route-0', 11, ['spacing'], sec=15)
    if second:
        add('spacing/1', 18, [route_task], count=s['gap'], kind='branch-gap')
        route_task = add('spacing/route-1', 11, ['spacing/1'], sec=15)
    add('spacing/complete', 12, [route_task], sec=10)
    add('view/spacing', 20, ['spacing/complete'], sec=45)
    fits = defaultdict(list)
    measurements = defaultdict(list)
    curves = defaultdict(list)
    fixed = {career(p, 64) for p in PARENTS}
    for part, name, w, points in grid(route):
        stage = 'I' if part == 'depth' else part
        before = {'Final': 'parents', 'I':'complete/Final','depth':'decide/I',
                  'II':'complete/I','III':'complete/II'}[part]
        rate = ('II' if part == 'depth' else part) + '-' + str(w)
        rank = (5 if name in fixed else 11) if part == 'Final' else {128:7,256:6,64:8}[w]
        for point in points:
            triple = []
            for seed in SEEDS:
                who = f'{name}/{seed}'
                age = s['ages'].get(who, 0)
                prev = (0, *FIRST, *DEEP)[(FIRST + DEEP).index(point)]
                deps = [before]
                if prev:
                    deps.append(f'fit/{who}/{prev}')
                left = max(0, point-max(prev,age))
                task = add(f'fit/{who}/{point}', rank, deps, train=left, rate=rate)
                if point == points[-1]:
                    fits[stage].append(task)
                key = f'measure/{name}-{seed}-{point}'
                triple.append(add(key, 13, [task], kind='measure'))
                measurements[part].append(key)
                if part=='Final' and name in fixed:
                    measurements['shared'].append(key)
            owner = 'II' if part=='depth' else stage
            curves[owner].append(add(f'curve/{name}/{point}', 23, ['view/anchors', *triple], kind='report'))
    add('nominate', 9, ['screens',*measurements['Final']], sec=90)
    nv = s['validation']
    if not s['nominated']:
        nv = round(nv * roster_factor)
    add('validations', 15, ['nominate'], count=nv, kind='validate')
    add('final-routing', 10, ['spacing/complete','nominate'], sec=90)
    first = [*measurements['shared'], *measurements['I']]
    add('decide/I', 3, ['complete/Final', *first], sec=45)
    full = [*first, *measurements['depth'], *measurements['II']]
    seals = {'Final':['nominate','validations','final-routing'],
             'I':['decide/I', *first, *measurements['depth']],
             'II':['complete/I', *full], 'III':['complete/II', *full, *measurements['III']]}
    reports, all_curves, training = [], [], list(main)
    def remaining(kind,st,prior):
        record=s.get('barriers',{}).get(kind+'/'+st)
        if not record:
            return prior
        point='low' if roster_factor<1 else 'high' if roster_factor>1 else 'seconds'
        factor=1 if st in s['blocks'] or kind in ('catalogue','review') else roster_factor
        return residual(record,point,factor)

    wave = s.get('active_wave') if roster_factor < 1 else None
    for st in STUDIES:
        training.extend(fits[st])
        add('train/'+st, 0, training)
        seal = add('seal/'+st, 3, seals[st], sec=remaining('seal',st,90))
        n = s['blocks'].get(st, round(ROSTERS[st] * roster_factor)*3)
        confirms = []
        if wave and wave['stage']==st and n:
            # The early scenario alone allows service already in flight.
            # Keep every block and wait for both groups to finish.
            active = min(n,wave['count'])
            confirms.append(add('panels/'+st+'/active',4,[seal],
                                count=active,kind='confirm',credit=wave['seconds']))
            n -= active
        confirms.append(add('panels/'+st, 4, [seal], count=n, kind='confirm'))
        finish = add('complete/'+st, 2, confirms, sec=remaining('complete',st,240))
        pub = add('publication/'+st, 14, [finish], sec=remaining('publication',st,180))
        all_curves.extend(curves[st])
        reports.append(add('catalogue/'+st, 24, [pub, *all_curves],
                           sec=remaining('catalogue',st,TIMES['catalogue'])))
    add('review/package', 28, [*aux, 'audit/historical', 'view/spacing', *reports, *all_curves],
        sec=remaining('review','package',420))
    return jobs
