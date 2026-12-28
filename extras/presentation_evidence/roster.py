"""Frozen presentation entrants. Read manifests and weight bytes, never race outcomes.

Rows are observation *deployments*. A second view of the same actor is not an
independent training seed. Each race must construct its own native_adapter.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

VERSION = 'scientific-correction-v2'
AGE = 1_572_864
CATS = ('Blitz', 'Atlas', 'Jolt')
CAT_SEEDS = (101, 67112, 67129)
BIPED_SEEDS = (86201, 86202, 86203)
CLOCK = {'cat-running': 400, 'biped-running': 2500, 'cat-hurdles': 600,
         'biped-hurdles': 1500}
EXPECTED = {'cat-running': 45, 'biped-running': 23, 'cat-hurdles': 3, 'biped-hurdles': 10}


def _read(p):
    return json.loads(p.read_bytes())


def _sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _check(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label}: expected {expected!r}, got {actual!r}')


def _sums(path):
    return {p: h for h, p in (line.split(maxsplit=1) for line in path.read_text().splitlines() if line)}


def _tensor_hash(path):
    # finals/learning.py hashes the concatenation of state tensor bytes. Read
    # the PPO archive's ordered numeric storages, never unpickle the model.
    with ZipFile(path) as z:
        items = [s for s in z.namelist() if '/data/' in s]
        order = sorted((int(s.rsplit('/', 1)[-1]), s) for s in items)
        _check([n for n, _ in order], list(range(len(order))), 'storage order')
        if not order:
            raise ValueError('missing tensor storage')
        return hashlib.sha256(b''.join(z.read(s) for _, s in order)).hexdigest()


def verify_entry(entry):
    """Reject altered deployment metadata, revisions or wrong race interfaces."""
    _check(entry['row_sha256'], _digest({k: v for k, v in entry.items() if k != 'row_sha256'}),
           'deployment fingerprint')
    _check(entry['evaluation'], VERSION, 'evaluation')
    r = entry['record']
    _check(r['checksum'], entry['sha256'], 'actor fingerprint')
    _check(r['body'], entry['event'].split('-')[0], 'body')
    expected = CLOCK[entry['event']]
    if entry['id'].startswith(('cat-exhibition-', 'cat-study-')):
        expected = 256
    elif entry['id'] == 'cat-hurdles-blitz':
        expected = 400
    _check(entry['clock'], expected, 'clock')
    if entry.get('interface_verified') is not True:
        raise ValueError('unverified interface')


def native_adapter(entry, act):
    """Wrap sim.load(record) once per race. One policy call per control step.

    The fixed race reader supplies the registered task clock, including any
    trained floor and input normalization. Two crossovers instead need a
    shorter Cat clock. Preserve all non-clock inputs and never edit the lane.
    """
    verify_entry(entry)
    n = entry['clock']
    if n == CLOCK[entry['event']]:
        return act
    tick = 0

    def predict(obs):
        nonlocal tick
        _check(len(obs), 21, 'native Cat features')
        native = obs.copy()
        native[20] = (n - min(tick, n)) / n
        tick += 1
        return act(native)
    return predict


def build(workspace: Path) -> dict:
    root = Path(workspace).resolve()
    extras = Path(__file__).resolve().parents[1]
    tier = extras/'tier1'
    finals = root/'finals'
    live = root/'olympics_live'
    corrected = root/'rl-correction-local'/VERSION
    rows, evidence = [], {}

    def ref(p):
        p = p.relative_to(root)
        key = str(p)
        if key not in evidence:
            evidence[key] = _sha(root/p)
        return key

    def add(uid, event, cohort, name, seed, path, checksum, proof, *, role,
            group='presentation', schema='tier1', recipe=None, clock=None,
            aliases=(), priority=2, comparison=None, record=None, **fields):
        body = event.split('-')[0]
        path = Path(path)
        sha = _sha(path)
        _check(sha, checksum, uid)
        if record is None:
            record = dict(body=body, name=name, path=str(path.relative_to(root)), checksum=sha,
                          group=group, schema=schema, recipe=recipe or {}, source=uid, view='')
        _check(root/record.get('weights', record['path']), path, 'checkpoint path')
        refs = {key: evidence[key] for key in map(ref, proof)}
        row = dict(id=uid, name=name, event=event, cohort=cohort, role=role,
                   seed=seed, aliases=list(aliases), priority=priority, clock=clock or CLOCK[event],
                   clock_hz=20 if body == 'cat' else 125, evaluation=VERSION,
                   source_version='historical' if corrected not in path.parents else VERSION,
                   sha256=sha, record=record, comparison=comparison, provenance=refs,
                   interface_verified=True, inference='deterministic clipped mean', **fields)
        row['row_sha256'] = _digest(row)
        verify_entry(row)
        rows.append(row)

    sums = _sums(root/'SHA256SUMS')
    pilot_sums = _sums(live/'SHA256SUMS')
    audit = tier/'evidence/audit.json'
    audit_cats = _read(audit)['running']
    for camp in CATS:
        slug = camp.lower()
        d = root/'runs'/('earth101' if camp == 'Blitz' else camp)
        cfg = d/'config.json'
        _check(_sha(cfg), sums[ref(cfg)], 'stage 2 settings')
        c = _read(cfg)
        _check((c['seed'], c['camp'], c['n_steps']), (101, camp, 256), 'stage 2 identity')
        p = d/'512.pt'
        add('cat-exhibition-'+slug, 'cat-running', 'Stage 2 exhibition · 12.8 s', camp, 101,
            p, sums[ref(p)], [cfg, root/'SHA256SUMS'], clock=256, role='exhibition',
            priority=1, arm=camp, update=512)
        for seed in range(40011, 40124, 16):
            d = finals/'evidence/study/PPO'/f'{seed}_{camp}'
            cfg, receipt, p = d/'config.json', d/'done.json', d/'1024.pt'
            c, done = _read(cfg), _read(receipt)
            _check((c['seed'], c['camp'], c['method'], c['n_steps'], done['rounds']),
                   (seed, camp, 'PPO', 256, 1024), 'eight-seed study')
            _check(_tensor_hash(p), done['final'], 'study tensor identity')
            add(f'cat-study-{seed}-{slug}', 'cat-running', 'Original study · 12.8 s', camp,
                seed, p, _sha(p), [cfg, receipt], clock=256, role='matched endpoint',
                comparison='original-12.8', arm=camp, update=1024,
                display_seed=seed == 40011, priority=1 if seed == 40011 else 2)
        d = live/'development20'/camp
        p = d/'512.pt'
        _check(_sha(p), pilot_sums[str(p.relative_to(live))], 'pilot archive')
        add('cat-pilot-'+slug, 'cat-running', '20 s pilot', camp, 101, p,
            audit_cats['101_'+camp]['checkpoints']['512'],
            [d/'config.json', live/'SHA256SUMS', audit], role='intermediate',
            aliases=[f'endurance/101_{camp}/512'], arm=camp, update=512,
            career=f'endurance/101_{camp}', priority=3)
        for seed in CAT_SEEDS:
            label = f'{seed}_{camp}'
            d = finals/'evidence/endurance'/label
            cfg, p = d/'config.json', d/'2048.pt'
            a = audit_cats[label]
            _check(_sha(cfg), a['config'], label)
            _check((a['rounds'], a['steps']), (2048, 4915200), 'endurance age')
            proof = [cfg, audit]
            aliases = []
            if camp == 'Blitz':
                manifest = tier/'entrants/cat-running/manifest.json'
                f, h = _read(manifest)[f'{seed}-T1']
                _check((_sha(tier/f), h), (a['checkpoints']['2048'],)*2, 'archived T1 actor')
                aliases.append(f'cat-tier1-{seed}-t1')
                proof.append(manifest)
            add(f'cat-endurance-{seed}-{slug}', 'cat-running', '20 s endurance', camp,
                seed, p, a['checkpoints']['2048'], proof, role='matched endpoint',
                aliases=aliases, comparison='endurance', arm=camp, update=2048,
                career='endurance/'+label, tier1_arm='T1' if aliases else None)

    for body, seeds in (('cat', CAT_SEEDS), ('biped', BIPED_SEEDS)):
        event = body+'-running'
        manifest = tier/'entrants'/event/'manifest.json'
        entrants = _read(manifest)
        for seed in seeds:
            for arm in (('T5', 'T6') if body == 'cat' else ('T1', 'T5', 'T6')):
                f, sha = entrants[f'{seed}-{arm}']
                add(f'{body}-tier1-{seed}-{arm.lower()}', event, 'Matched Tier 1 · 20 s', arm,
                    seed, tier/f, sha, [manifest], comparison='tier1-'+body, tier1_arm=arm,
                    role='matched endpoint', arm=arm, update=2048 if body == 'cat' else 3000)

    for label, chosen in [('walker1', 832), ('walker3', 512)]:
        d = live/'development20'/label
        cfg, choice, done = d/'config.json', d/'finish20.json', d/'done.json'
        for f in (cfg, choice, done):
            _check(_sha(f), pilot_sums[str(f.relative_to(live))], label)
        _check((_read(choice)['chosen']['round'], _read(done)['rounds'], _read(cfg)['limit']),
               (chosen, 1536, 2500), 'walker milestones')
        for tag, age in [('selected', chosen), ('final', 1536)]:
            p = d/f'{age}.pt'
            add(f'biped-{label}-{tag}', 'biped-running', '20 s walker pilot', label+' '+tag,
                _read(cfg)['settings']['seed'], p, pilot_sums[str(p.relative_to(live))],
                [cfg, choice, done, live/'SHA256SUMS'], role=tag, schema='raw-biped',
                update=age, career=label, priority=3)

    cards = extras/'live/specialists/roster.json'
    roster = _read(cards)['runners']
    walker = finals/'live/roster/walker.json'
    stride = _read(walker)
    for key in ('walkBase', 'stride', 'flat', 'ice', 'all', 'mix', 'leg', 'moon',
                'walkRace', 'walkSecond', 'catRace', 'catSecond', 'catBase'):
        card = roster[key]
        name, recipe, sha = card['name'], card['cfg'], card['sha256']
        path, proof = cards.parent/card['file'], [cards]
        seed = recipe.get('seed')
        if name == 'Stride':
            _check(sha, stride['hashes']['walker-2.pt'], 'Stride export')
            seed = stride['cfg']['seed']
            proof.append(walker)
        if key == 'catBase':
            _check(sha, audit_cats['101_Blitz']['checkpoints']['2048'], 'Blitz control')
            seed = 101
            proof.append(audit)
        if not seed:
            raise ValueError('Missing specialist seed '+name)
        if key.startswith('cat'):
            events = ['cat-hurdles']
        else:
            events = ['biped-running']
            if key in ('walkRace', 'walkSecond'):
                events.append('biped-hurdles')
        for event in events:
            slug = name.lower()
            if name == 'Stride':
                slug += '-'+recipe['task']
            uid = ('biped' if event == 'biped-running' else event)+'-'+slug
            aliases = ['biped-stride-walk'] if key == 'stride' else []
            add(uid, event, 'Historical specialists', name, seed, path, sha, proof,
                schema='legacy', group='exhibition', recipe=recipe, priority=1,
                role='control' if recipe.get('parent') else 'representative',
                alias_of=aliases[0] if aliases else None, registered_view=key,
                origin=card['source'], clock=400 if key == 'catBase' else None)

    protocol, lineage = corrected/'protocol.json', corrected/'lineage.json'
    lock = _read(protocol)
    active = _read(corrected.parent/'r41/active.json')
    _check((_sha(protocol), _sha(lineage)), (active['protocol'], active['lineage']),
           'registered correction evidence')
    _check((lock['version'], lock['lineage']), (VERSION, _sha(lineage)), 'corrected registration')
    book = _read(lineage)
    spring = roster['walkRace']
    label = '74112-randomized'
    d = corrected/'ancestry/tier/motor'/label
    done = _read(d/'done.json')
    _check((done['age'], done['body'], done['parent'], done['method'], done['decisions']),
           (48, 'biped', spring['sha256'], 'randomized', book['tier'][label]['decisions']),
           'corrected Living')
    _check(done['seed'], 84112, 'optimizer seed')
    _check(_sha(d/'progress.json'), done['progress'], 'Living training receipt')
    add('biped-hurdles-living', 'biped-hurdles', 'Corrected Living', 'Living randomized',
        74112, d/'update-48.pt', done['actor'], [cards, protocol, lineage, d/'done.json'],
        schema='legacy', recipe=spring['cfg'], optimizer_seed=done['seed'],
        parent_sha256=done['parent'], priority=1, role='representative', update=48)

    prior = tier/'evidence/prior_fits.csv'
    with prior.open(newline='') as stream:
        wide = next(r for r in csv.DictReader(stream) if r['trial'] == 'horizon/wide')
    parent = book['runs']['geometry/207731-familiar']['job']['parent']
    _check((parent['name'], parent['checksum'], parent['recipe']['seed']),
           ('horizon/wide/1536', wide['final'], int(wide['seed'])), 'Wide parent')
    add('biped-hurdles-wide', 'biped-hurdles', 'Historical specialists', 'Horizon / Wide',
        int(wide['seed']), root/parent['path'], wide['final'], [prior, protocol, lineage],
        role='frozen parent', priority=1, record=parent, update=1536)
    for seed in (207731, 207732, 207733):
        for arm in ('familiar', 'randomized'):
            label = f'{seed}-{arm}'
            d = corrected/'ancestry/geometry'/label
            registration = book['runs']['geometry/'+label]
            job = _read(d/'job.json')
            _check(_sha(d/'job.json'), registration['archive'], label)
            _check(job, registration['job'], label)
            _check((job['seed'], job['layout_arm'], job['parent']), (seed, arm, parent), label)
            p = d/f'policy-{AGE}.pt'
            state = d/f'state-{AGE}.json'
            saved, actor = _read(state), _read(p.with_suffix('.json'))
            _check((saved['age'], saved['semantics'], _sha(state.with_suffix('.pt'))),
                   (AGE, lock['semantics'], saved['sha']), 'corrected geometry state')
            _check((actor['age'], actor['commands']), (AGE, AGE), 'geometry budget')
            r = dict(parent, name='Geometry '+label, weights=str(p), checksum=actor['sha'],
                     activation=job['cfg']['activation'], residual=False, parent=parent)
            add('biped-geometry-'+label, 'biped-hurdles', 'Corrected geometry pilot',
                'Geometry '+arm, seed, p, actor['sha'],
                [protocol, lineage, d/'job.json', state, p.with_suffix('.json')],
                record=r, role='matched intermediate', arm=arm, decisions=AGE,
                priority=1, comparison='geometry', parent_sha256=parent['checksum'])

    _check(dict(Counter(r['event'] for r in rows)), EXPECTED, 'roster coverage')
    _check(len({r['id'] for r in rows}), len(rows), 'unique deployment IDs')
    return dict(entries=rows, protocol=VERSION, entries_sha256=_digest(rows), omissions=[
        'Three Cat Tier 1 T1 roles reuse the corresponding endurance Blitz endpoints.',
        'Stride walk and physics are registered views of one actor. Count it once for training.',
        'walker3/1280 was selected for multiple durations. The 20 s selection is walker3/512.',
        'Later Atlas and Jolt endurance sweeps outside the paired three-seed cohort are deferred.',
        'The official shortlist owns corrected finalists. Supplementary scoring cannot add to it.',
        'Earth102 is a separate Earth seed outside the original exhibition trio.',
        'Swimmers, alternate limbs and unrelated training studies are outside the presentation.',
    ])
