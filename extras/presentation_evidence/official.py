"""Read completed correction-v2 comparisons without importing or starting the scheduler.

A study is a release boundary, not a row. Never inspect a partial confirmation
panel. No ranking or nomination is performed by this view.
"""
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean

VERSION = 'scientific-correction-v2'
STUDIES = ('Final', 'I', 'II', 'III')
SEEDS = (209101, 209102, 209103)
TIERS = ('ordinary', 'hard', 'nominal')
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, sqlite3.Error)
SPEED = 'Finishers m/s'
PAIR = 'Paired Δ m/s'
NOTE = ('Speed covers finishers only. Paired speed uses the same successful races for both athletes '
        'and is withheld below 20 joint finishes. Counts refer to scenarios per policy.')


def require(ok):
    if not ok:
        raise ValueError('Unverified corrected evidence')


def sha(data):
    return sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == expected)
    return json.loads(raw)


def block(title, priority, status='pending', note='Waiting for a complete verified block.',
          columns=(), rows=(), sources=()):
    result = dict(title=title, priority=priority, status=status, note=note,
                  columns=list(columns), rows=list(rows), sources=list(sources))
    require('academy' not in json.dumps(result, allow_nan=False).lower())
    return result


def visible(record):
    return all(not any(word in str(record.get(k, '')).lower() for word in ('academy','memory.'))
               for k in ('view', 'name', 'group', 'source', 'schema', 'experiment'))


class Snapshot:
    """Copy only finished ledger entries, then release the SQLite reader before file IO."""
    def __init__(self, workspace):
        self.local = Path(workspace) / 'rl-correction-local'
        self.root = self.local / VERSION
        active = read(self.local / 'r41/active.json')
        self.semantics = active['semantics']
        self.protocol = active['protocol']
        self.lineage = active['lineage']
        protocol = read(self.root / 'protocol.json', self.protocol)
        require(protocol['version'] == VERSION and not protocol.get('test_only')
                and protocol['lineage'] == self.lineage
                and self.lineage == sha((self.root / 'lineage.json').read_bytes()))
        uri = (self.local / 'work.sqlite').absolute().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            self.done = {job: (token, receipt) for job, token, receipt in
                         db.execute("SELECT id,token,receipt FROM task WHERE status='done'")}
        self.result = lru_cache(None)(self._result)

    def _result(self, job):
        token, receipt = self.done[job]
        require(token and receipt)
        ticket = read(self.local / 'receipts' / (sha(job.encode()) + '.json'), receipt)
        require(ticket['task'] == job and ticket['token'] == token)
        return ticket['result']

    def native_actor(self, entry):
        if 'i' in entry:
            record = read(self.root / 'common/records' / (entry['i'] + '.json'))
            require(record.get('source_v1', record['checksum']) == entry['original'] and visible(record))
            return record['checksum']
        if 'base' in entry:
            base = entry['base']
            if isinstance(base, str):
                base = {'run': base}
            if 'frozen' in base:
                return entry['original']
            job = self.root / 'ancestry' / base['run'] / 'job.json'
            # Derive the job identity from a completed continuation of this very parent.
            age = base.get('age', 3145728)
            parent = read(job, self.result(f"prior/{base['run']}/{age}")['spec'])['parent']
            if 'original' in entry:
                require(parent['checksum'] == entry['original'])
            return parent['checksum']
        if 'frozen' in entry:
            return entry['original']
        receipt = self.result(f"prior/{entry['run']}/{entry['age']}")
        require(receipt['age'] == entry['age'])
        return receipt['actor']


def counts(rows, ref=None):
    finished = [x['distance']/x['time'] for x in rows if x['finish']]
    speed = round(fmean(finished), 3) if finished else '—'
    result = [f'{len(finished)}/{len(rows)}', speed]
    if ref is None:
        return [*result, '—', '—', '—']
    delta = [x['distance']/x['time'] - y['distance']/y['time']
             for x, y in zip(rows, ref, strict=True) if x['finish'] and y['finish']]
    change = (len(finished) - sum(bool(x['finish']) for x in ref)) / len(rows)
    return [*result, round(change*100, 2), len(delta), round(fmean(delta), 3) if len(delta) >= 20 else '—']


def aligned(rows, panel, distance, shared):
    """Validate paired physical inputs in addition to the worker's sealed row hash."""
    require(len(panel) == len(rows) == len({r['key'] for r in panel}) and rows)
    by_key = {r['key']: r for r in rows}
    for case in panel:
        r = by_key[case['key']]
        require(all(r[k] == v for k, v in case.items()))
        require(r['distance'] == distance and r['physics'] is not None and r['start'] is not None)
        require(r.get('layout') is not None or r.get('sections') is not None)
        require(r['finish'] in (True, False))
        if r['finish']:
            require(r['time'] > 0 and math.isfinite(r['time']))
        fingerprint = tuple(r.get(k) for k in ('start', 'physics', 'sections', 'layout', 'tape'))
        require(shared.setdefault(r['key'], fingerprint) == fingerprint)
    return [by_key[c['key']] for c in panel]


def paired_rows(runs, candidates, distance):
    by_tier = {name: {t: [r for r in rows if r['tier'] == t] for t in TIERS}
               for name, rows in runs.items()}
    for name, refs in candidates.items():
        for ref in refs or [None]:
            for tier, rows in by_tier[name].items():
                if rows:
                    other = by_tier[ref][tier] if ref else None
                    yield [name, distance, tier, ref or '—', *counts(rows, other)]


COLUMNS = ['Policy', 'm', 'Panel', 'Compared with', 'Finishes', SPEED, 'Δ pp', 'Joint n', PAIR]


def native_token(group, entry):
    return digest([{k: v for k, v in group.items() if k not in ('entries', 'seal')}, entry])


def distillation_control(name, entries):
    """Mirror the registered SD-HPO control mapping, including reduced-rate arms."""
    if ':' not in name:
        return None
    seed,arm=name.split(':',1)
    if arm.startswith('control'):
        return None
    if arm.startswith(('kl-','tuned-r')):
        control='control-'+arm.split('-')[-1]
    else:
        control='control-half' if arm.endswith('-half') else 'control'
    other=seed+':'+control
    return other if other in entries else None


def native_group(snapshot, group, seal):
    panel = group['cases']
    if panel == 'geometry':
        panel = [dict(key=1620600700+i, tier='ordinary' if i < 36 else 'hard') for i in range(48)]
    require(len(panel) == group['count'])
    parent = 'parent' if group['mode'] == 'sd' else 'frozen-parent'
    require(parent in group['entries'])
    runs, shared, refs = {}, {}, {}
    for name, entry in group['entries'].items():
        token = native_token(group, entry)
        job = snapshot.result('native/' + token)
        packet = read(snapshot.root / 'native/evaluations' / (token + '.json'), job['sha'])
        require(packet['id'] == token and packet['registration'] == seal
                and packet['semantics'] == snapshot.semantics and packet['actor'] == snapshot.native_actor(entry)
                and packet['row_hash'] == digest(packet['rows']) and job['cases'] == len(panel))
        runs[name] = aligned(packet['rows'], panel, group['line'], shared)
        refs[name] = [] if name == parent else [parent]
        if name.endswith('-treatment'):
            refs[name].append(name.removesuffix('treatment') + 'control')
        elif name.endswith('-randomized') and name.split('-')[0].isdigit():
            refs[name].append(name.removesuffix('randomized') + 'familiar')
        elif group['mode']=='sd':
            matched=distillation_control(name,group['entries'])
            if matched:
                refs[name].append(matched)
    return list(paired_rows(runs, refs, group['line']))


def priority(name):
    if 'geometry/' in name or 'domain-randomization' in name or 'warm-hpo' in name:
        return 2
    if 'prior-policy' in name or 'wide' in name:
        return 4
    if name.startswith('sd/'):
        return 5
    if 'rival' in name:
        return 7
    return 9


def native(snapshot):
    """One sealed paired experiment can be checked before all unrelated native work ends."""
    if 'earlier' not in snapshot.done:
        return [block('Registered running, hurdle and self-distillation panels', 2)]
    seal = snapshot.result('earlier')['sha']
    registration = read(snapshot.root / 'native/earlier.json', seal)
    require((registration['lineage'], registration['semantics']) == (snapshot.lineage, snapshot.semantics))
    groups = defaultdict(list)
    for name, g in registration['design'].items():
        if g['mode'] in ('track', 'sd'):
            # Keep both distances together whenever they were registered together.
            groups[name.rsplit('-', 1)[0] if g['mode'] == 'sd' else name].append(g)
    blocks = []
    waiting = Counter()
    for name, members in sorted(groups.items()):
        level = priority(name)
        split = members[0]['split']
        label = name.replace('seal-', '').replace('/', ' · ')
        tickets = ['native/' + native_token(g, v) for g in members for v in g['entries'].values()]
        if any(k not in snapshot.done for k in tickets):
            waiting[level] += 1
            continue
        try:
            if split == 'independent' and members[0]['mode'] == 'sd':
                require(sorted(g['line'] for g in members) == [24, 48])
            rows = []
            for g in members:
                require(g['split'] == split and g['entries'] == members[0]['entries'])
                rows.extend(native_group(snapshot, g, seal))
            limits = ', '.join(f"{g['line']} m in {g['cap']} s" for g in members)
            phase = {'independent': 'Independent', 'validation': 'Validation', 'dev': 'Development'}[split]
            blocks.append(block(f'{phase} · {label}', level,
                                'verified' if split == 'independent' else 'development',
                                f'{limits}. Complete matched block. Descriptive results only. {NOTE}',
                                COLUMNS, rows, ['native/earlier.json', name, seal]))
        except ERRORS:
            blocks.append(block(label, level, note='Held for a panel or identity mismatch.'))
    for level, n in waiting.items():
        blocks.append(block(f'{n} matched blocks in progress', level))
    return blocks


def event_field(snapshot, phase, design, evidence, roster, race, group, seal):
    ids = design['choices'][race][group]
    nominees = set(design['eligible'][race][group])
    extras = set(design['comparators'][race][group])
    require(set(ids) == nominees | extras and len(set(ids)) == len(ids) and not nominees & extras)
    distance = roster[race]['line']
    runs, labels, shared = {}, {}, {}
    for i in ids:
        record = roster['records'][i]
        filename = f'v2/{phase}/{group}/{race}/{i}.json'
        job = snapshot.result(f'events/v2/{phase}/{group}/{race}/{i}')
        require(job['sha'] == evidence['receipts'][filename] and job['count'] == len(design['panel']))
        packet = read(snapshot.root / 'native/events' / filename, job['sha'])
        require(packet['actor'] == record['checksum'] and packet['seal'] == seal
                and packet['stamp'] == digest(packet['rows']) and packet['adapter'] == snapshot.semantics)
        rows = aligned(packet['rows'], design['panel'], distance, shared)
        for tier, observed in evidence['panels'][group+'-'+race][i].items():
            subset = [r for r in rows if r['tier'] == tier]
            require(observed['n'] == len(subset) and observed['finishes'] == sum(r['finish'] for r in subset))
        if visible(record):
            role = 'comparison only' if i in extras else 'entrant'
            labels[i] = f"{record['name']} · {i} ({role})"
            runs[i] = rows
    # A fixed roster anchor avoids using independent results for a comparator choice.
    anchor = next((k for k in roster['anchors'] if k in runs), None)
    comparisons = {i: [anchor] if anchor and i != anchor else [] for i in runs}
    return [[labels[i], m, tier, labels.get(ref, '—'), *stats]
            for i, m, tier, ref, *stats in paired_rows(runs, comparisons, distance)]


def events(snapshot):
    prefix = 'events/v2'
    title = 'Corrected fixed-distance v2'
    if prefix not in snapshot.done:
        return [block(title, 3)]
    root = snapshot.root / 'native/events/v2'
    start = snapshot.result(prefix)
    expected = None
    result = []
    for phase, n in [('dev', 32), ('validation', 48), ('independent', 224)]:
        job = prefix + '/' + phase
        if job not in snapshot.done:
            result.append(block(f'{title} · {phase}', 3))
            break
        lock = read(root / (phase + '.json'), start['sha'])
        roster = read(root / 'roster.json', lock['roster'])
        require(roster['version'] == 'v2' and roster['semantics'] == snapshot.semantics)
        fields = roster['fields']
        require(set(fields) == {'biped-hurdles', 'biped-running', 'cat-hurdles', 'cat-running'})
        if expected is None:
            expected = {'primary': {k: v['ids'] for k, v in fields.items()}}
        done = snapshot.result(job)
        evidence = read(root / (phase + '-verified.json'), done['verified'])
        require(evidence['seal'] == start['sha'] and len(lock['panel']) == n
                and evidence['eligible'] == lock['eligible'] == expected
                and evidence['comparators'] == lock['comparators']
                and set(lock['choices']) == ({'primary', 'extended'} if phase == 'independent' else {'primary'}))
        if phase == 'independent':
            require([q['key'] for q in lock['panel']] == list(range(2131601000, 2131601224)))
        count = 0
        for race, groups in lock['choices'].items():
            require(groups.keys() == fields.keys())
            for group, ids in groups.items():
                count += len(ids)
                rows = event_field(snapshot, phase, lock, evidence, fields[group], race, group, start['sha'])
                label = f'{title} · {group} · {race} · {phase}'
                result.append(block(label, 3, 'verified' if phase == 'independent' else 'development',
                                    f'{n} starts per entrant. First displayed roster anchor as reference. '
                                    f'Presentation subset. Extended coverage follows the registered shortlist. {NOTE}',
                                    COLUMNS, rows, [job, done['verified']]))
        require(count == start['tasks'] == len(evidence['receipts']))
        start, expected = done, evidence['next_eligible']
    return result


def curves(snapshot):
    """A development point is usable once all three exact seed measurements passed."""
    latest, totals = {}, Counter()
    series = defaultdict(list)
    for job in snapshot.done:
        if not job.startswith('curve/'):
            continue
        _, career, age = job.split('/')
        path = snapshot.root / 'reports/points' / f'{career}-{age}.json'
        cells = read(path, snapshot.result(job)['sha'])
        expected = set(product(SEEDS, ('dev', 'validation'), (24, 48), TIERS))
        require(len(cells) == len(expected))
        stage = cells[0]['stage']
        require(stage in STUDIES)
        for q in cells:
            s, phase, m, tier = (q[k] for k in ('seed', 'split', 'metres', 'tier'))
            expected.remove((s, phase, m, tier))
            ident = f'{career}-{s}-{age}'
            fit = snapshot.result(f'fit/{career}/{s}/{age}')
            require((q['stage'], q['career'], q['age'], q['id'], q['actor']) ==
                    (stage, career, int(age), ident, fit['actor']))
            require(snapshot.result('measure/' + ident)[phase][m//24 - 1])
            require(0 <= q['finishes'] <= q['n'] and 0 <= q['parent_joint'] <= q['finishes'])
            require(q['n'] == dict(dev=dict(nominal=12, ordinary=36, hard=24),
                                    validation=dict(nominal=32, ordinary=96, hard=48))[phase][tier])
        for q in cells:
            series[stage,q['split']].append([career,int(age),q['seed'],q['metres'],q['tier'],
                                             q['finishes']/q['n'],q.get('speed'),q['parent_rate']])
        totals[stage] += 1
        if int(age) > latest.get((stage, career), (0,))[0]:
            latest[stage, career] = int(age), cells
    result = []
    for stage, total in totals.items():
        for phase in ('dev', 'validation'):
            rows = []
            for (study, career), (age, cells) in sorted(latest.items()):
                if study != stage:
                    continue
                for q in cells:
                    if q['split'] != phase:
                        continue
                    joint = q['parent_joint']
                    pace = round(100*q['parent_paired_speed'], 2) if joint >= 20 else '—'
                    rows.append([career, age, q['seed'], q['metres'], q['tier'],
                                 f"{q['finishes']}/{q['n']}", round(100*q['parent_rate'], 2), joint, pace])
            label = 'Final Robustness' if stage == 'Final' else 'Critic ' + stage
            result.append(block(f"{label} · {'Development' if phase == 'dev' else 'Validation'}",
                                6 if stage == 'Final' else 8, 'development',
                                f'{total} complete three-seed points. Latest complete point per arm. '
                                'Relative speed compares the frozen parent on at least 20 joint finishes. '
                                'These data do not establish an independent gain.',
                                ['Career', 'Decisions', 'Seed', 'm', 'Panel', 'Finishes',
                                 'Parent %', 'Joint n', 'Paired Δ %'], rows, ['reports/points', 'curve/']))
            result[-1]['series'] = sorted(series[stage,phase])
    return result


def checked_study(snapshot, stage):
    """Use the authenticated publisher's arithmetic, never provisional CSV/HTML.

    The producer has rebuilt the statistics and scenario identities from every row
    before publication. Re-bind its manifest and all worker tokens here without
    loading or scoring the independent race banks again.
    """
    root = snapshot.root / 'studies' / stage
    complete = snapshot.result('complete/' + stage)
    proof = read(root / 'complete.json', complete['proof'])
    lock = read(root / 'confirmation-lock.json')
    lock_sha = sha((root / 'confirmation-lock.json').read_bytes())
    require(stage == proof['study'] == lock['study'] == complete['stage'])
    require(proof['seal'] == digest(lock) == complete['seal'] == snapshot.result('seal/' + stage)['seal'])
    require(proof['decisions'] == lock['selection'])
    protocol = read(root / 'protocol.json', lock['protocol'])
    require(protocol['registration'] == snapshot.protocol and protocol['stage'] == stage)
    pos = STUDIES.index(stage)
    previous = snapshot.result('complete/' + STUDIES[pos-1])['proof'] if pos else None
    require(protocol['prior'] == previous)
    read(root / 'selection.json', lock['selection'])
    read(root / 'selection-inputs.json', lock['inputs'])
    read(root / 'extension.json', lock['extension'])
    if stage in ('II', 'III'):
        read(root / 'interactions.json', proof['interactions'])
    manifest = read(root / 'confirmed-receipts.json', proof['manifest'])
    require(len(proof['receipts']) == len(manifest) == 6 * len(lock['records']) > 0)
    for b, keys in enumerate(lock['keys']):
        base = 2132000000 + 10000*pos + 1000*b
        require(keys == list(range(base, base+176)))
    require(len(lock['keys']) == 3 and set(lock['identities']) == set(lock['records']))
    for i, r in lock['records'].items():
        require(lock['identities'][i] == digest([VERSION, snapshot.semantics, r['checksum'],
                                                 r['schema'], r['view'], r.get('activation', 'native'),
                                                 r['recipe'], bool(r.get('residual')), bool(r.get('weights'))]))
        for b in range(3):
            ticket = snapshot.result(f'confirm/{stage}/{i}/{b}')
            for n in ('1', '2'):
                key = f'{i}/{n}/{b}'
                path = key if stage == 'Final' else f'races/fresh{b}/{n}/{i}.json'
                require(ticket[n] and proof['receipts'][key] == ticket[n] == manifest[path])
    finding = read(snapshot.root / 'reports' / (stage + '-finding.json'))
    require(finding == snapshot.result('publication/' + stage)['findings'])
    require(finding['seal'] == lock_sha and finding['stage'] == stage and finding['size'] == len(lock['records']))
    verdict = read(root / 'verdict.json', proof['verdict'])
    require(set(verdict['metrics']) == set(lock['records']) and finding['primary'] == verdict['primary'] == lock['primary'])
    require(set(finding['champions'] + finding['parent_gains']) <= set(lock['allowed']))
    return lock, finding, verdict


def study(snapshot, stage):
    label = 'Final Robustness' if stage == 'Final' else 'Critic ' + stage
    priority_group = 6 if stage == 'Final' else 8
    if 'publication/' + stage not in snapshot.done:
        return [block(label + ' · independent', priority_group)]
    lock, finding, verdict = checked_study(snapshot, stage)
    # Only registered comparisons. Fallback and unqualified endpoints are
    # descriptive. They can never turn into new champions through this view.
    if stage == 'Final':
        contrasts = [('Registered', lock['primary'], 'Living'), ('Eligibility-aware', lock['qualified_primary'], 'Living')]
        contrasts += [('Weight interpolation', i, 'Living') for i in ('Mix1', 'Mix2', 'Mix3') if i in lock['records']]
    else:
        contrasts = [(method, q['treatment'], q['control']) for method, arms in lock['methods'].items() for q in arms]
        contrasts += [('Parent', i, r['base_id']) for i, r in lock['records'].items()
                      if 'base_id' in r and r['base_id'] in verdict['pairs'].get(i, {})]
    rows = []
    for method, i, ref in contrasts:
        if not visible(lock['records'][i]) or not visible(lock['records'][ref]):
            continue
        for n in ('1', '2'):
            values = verdict['metrics'][i][n]
            pair = verdict['pairs'][i][ref][n] if ref != i else None
            for tier, size in zip(TIERS, (288, 144, 96)):
                q = values[tier]
                require(q['n'] == size and 0 <= q['finishes'] <= size)
                diff = pair[tier] if pair else None
                if diff:
                    require(0 <= diff['joint'] <= q['finishes'])
                rows.append([method, i, 24*int(n), tier, ref, f"{q['finishes']}/{size}",
                             round(q['pace'], 3) if q['pace'] is not None else '—',
                             round(100*diff['finish_change'], 2) if diff else '—', diff['joint'] if diff else '—',
                             round(diff['pace_change'], 3) if diff and diff['joint'] >= 20 else '—',
                             'yes' if i in lock['allowed'] else 'no',
                             ('hard regression' if pair['hard_warning'] else 'retained' if pair['retained']
                              else 'nominal regression') if pair else 'fallback'])
    note = (f"Three fresh blocks of 176 starts per distance. {len(finding['ineligible'])} of "
            f"{finding['n']} registered picks failed eligibility. Eligibility alone does not establish superiority. "
            f"{NOTE}")
    if stage == 'Final':
        note += ' ' + finding['recommendation']
    card = block(label + ' · independent', priority_group, 'verified', note,
                 ['Comparison', *COLUMNS, 'Eligible', 'Retention'], rows,
                 [f'studies/{stage}/complete.json', f'reports/{stage}-finding.json', finding['seal']])
    # Use the producer's verified claims only. A fast single row cannot promote a study.
    gains = set(finding['champions'] + finding['parent_gains'])
    card['highlight'] = any(row[1] in gains and row[-2]=='yes' for row in rows)
    return [card]


def collect(workspace):
    """Return standalone, independently verified sections. Caller enforces the science gates."""
    try:
        snapshot = Snapshot(workspace)
    except ERRORS:
        return [block('Corrected evidence', 1, note='Waiting for the official ledger and pinned registration.')]
    blocks = []
    for title, level, fn in [('Native panels', 2, native), ('Fixed-distance v2', 3, events), ('Living', 7, living),
                             ('Learning curves', 6, curves),
                             *((s, 6 if s == 'Final' else 8, lambda x, stage=s: study(x, stage)) for s in STUDIES)]:
        try:
            blocks.extend(fn(snapshot))
        except ERRORS:
            blocks.append(block(title, level, note='Held for incomplete or inconsistent evidence.'))
    return sorted(blocks, key=lambda b: b['priority'])



def living(snapshot):
    """Read corrected Living output receipts only. Never open a protected scenario bank."""
    title='Living · ordinary, randomized and adversarial training'
    arms=('ordinary','randomized','adversarial')
    tags=[(0,'parent')]+list(product((74111,74112,74113),arms))
    tasks=['tier-layout']+[f'tier-score/{s}-{a}' for s,a in tags]
    if not all(j in snapshot.done for j in tasks):
        return [block(title,7)]
    root=snapshot.root/'ancestry/tier'
    proof=snapshot.result('tier-layout')['sha']
    seal=read(root/'challenge.json',proof)['seal']
    actors=read(root/'sealed.json',seal)['actors']
    lineage=read(snapshot.root/'lineage.json',snapshot.lineage)['tier']
    panels=('ordinary','height','spacing','both')
    rows, poses, controls=[],{},{}
    for seed,arm in tags:
        label=f'{seed}-{arm}'
        ticket=snapshot.result('tier-score/'+label)
        packet=read(root/'final'/(label+'.json'),ticket['sha'])
        require((packet['seed'],packet['arm'],packet['body'],packet['sealed'])==(seed,arm,'biped',seal))
        if seed:
            done=read(root/'motor'/label/'done.json')
            require(packet['actor']==actors[label]==done['actor'] and
                    done['seed']==seed+10000 and done['method']==arm and
                    done['decisions']==98304 and done['parent']==lineage[label]['parent']==parent)
        else:
            parent=packet['actor']
            require(parent==lineage['74111-ordinary']['parent'])
        expected=[(k,t) for k in range(2131400000,2131400096) for t in panels]
        if seed:
            expected.extend((k,'attacked') for k in range(2131401000,2131401096))
        require(len(packet['rows'])==len(expected)==ticket['episodes'])
        sections=defaultdict(list)
        for r,(key,tier) in zip(packet['rows'],expected,strict=True):
            require((r['key'],r['panel'])==(key,tier) and poses.setdefault(key,r['start'])==r['start']
                    and bool(r['legal'])==(r['time'] is not None))
            if r['legal']:
                require(r['time']==r['stop']*.002>0 and not r['hit'] and not r['fall'] and r['prefix']==3)
            require((0<=r['choice']<6)==(tier=='attacked'))
            sections[tier].append(r)
        for tier,cases in sections.items():
            ok=[r['time'] for r in cases if r['legal']]
            # The opponent responds to each runner. An equal start need not yield an equal course.
            if arm=='ordinary' and tier!='attacked':
                controls[seed,tier]=cases
            ref=controls.get((seed,tier)) if arm!='ordinary' else None
            delta=([a['time']-b['time'] for a,b in zip(cases,ref,strict=True)
                    if a['legal'] and b['legal']] if ref else [])
            rows.append([seed or '—',arm,tier,f'{len(ok)}/96',round(fmean(ok),3) if ok else '—',
                         len(delta) if ref else '—',round(fmean(delta),3) if len(delta)>=20 else '—'])
    return [dict(block(title,7,'verified',
        'Three training pairs per contrast, 96 starts per condition. Time changes are paired with '
        'ordinary practice for the same seed. Negative means faster. An adaptive rival can choose '
        'different courses so attacked races are descriptive only.',
        ['Seed','Practice','Course','Legal','Finisher s','Joint n','Paired Δ s'],rows,
        ['ancestry/tier/challenge.json',proof,seal]),technique=True)]
