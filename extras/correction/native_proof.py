"""Independent file checks at closeout. Also called by the standard-library publisher."""
from .ledger import keyfile
from .provenance import OUT, LOCAL, check, checksum
from .inventory import read, tier_root
from .native_plan import signature


def verify_release(tasks):
    root = OUT / 'native'

    def result(job):
        receipt = keyfile(LOCAL / 'receipts', job, '.json')
        check(checksum(receipt), tasks[job], 'worker receipt')
        saved = read(receipt)
        check(saved['task'], job, 'worker ownership')
        return saved['result']

    for study in ('legacy-finals', 'earlier'):
        plan = root / (study + '.json')
        final = root / (study + '-complete.json')
        check(checksum(plan), result(study)['sha'], 'native plan')
        check(checksum(final), result('verified/' + study)['sha'], 'native summary')
        evidence = read(final)
        check(evidence['registration'], checksum(plan), 'native registration')
        for group, spec in read(plan)['design'].items():
            for name, entry in spec['entries'].items():
                token = signature(spec, entry)
                check(evidence['summaries'][group][name]['id'], token, 'native row ownership')
                sha = checksum(root / 'evaluations' / (token + '.json'))
                check(sha, evidence['checksums'][token], 'native score file')
                check(sha, result('native/' + token)['sha'], 'native score receipt')
                if spec['mode']=='reset':
                    from .access_identity import checkpoint
                    actor=checkpoint(spec,entry)[1]
                    check(evidence['summaries'][group][name]['actor'],actor,'released Access actor')
                    check(read(root/'evaluations'/(token+'.json'))['actor'],actor,'released reset receipt')
    tier = tier_root()
    check(checksum(tier / 'challenge.json'), result('tier-layout')['sha'], 'Living layout')
    check(checksum(tier / 'bank/test.json'), read(tier / 'challenge.json')['test'], 'Living layouts')
    lock = checksum(tier / 'sealed.json')
    check(lock, read(tier / 'challenge.json')['seal'], 'Living seal')
    for seed in (0, 74111, 74112, 74113):
        for arm in (('ordinary', 'randomized', 'adversarial') if seed else ('parent',)):
            tag = f'{seed}-{arm}'
            p = tier / 'final' / (tag + '.json')
            check(checksum(p), result('tier-score/' + tag)['sha'], 'Living outcomes')
            check(read(p)['sealed'], lock, 'Living lock')

    verify_events(root, result)


def verify_events(root, result):
    for version in ('v1', 'v2'):
        directory = root / 'events' / version
        previous = result('events/' + version)
        roster = checksum(directory / 'roster.json')
        eligible = {'primary':{g:entry['ids'] for g,entry in read(directory / 'roster.json')['fields'].items()}}
        for split in ('dev', 'validation', 'independent'):
            prefix = 'events/' + version + '/' + split
            plan = directory / (split + '.json')
            check(checksum(plan), previous['sha'], 'event panel')
            design = read(plan)
            check(design['roster'], roster, 'event roster')
            check(design['eligible'], eligible, 'registered advancement')
            check(previous['tasks'], sum(len(ids) for groups in design['choices'].values()
                                         for ids in groups.values()), 'event task count')
            final = directory / (split + '-verified.json')
            previous = result(prefix)
            check(checksum(final), previous['verified'], 'verified score list')
            evidence = read(final)
            check(evidence['seal'], checksum(plan), 'event input')
            check((evidence['eligible'],evidence['comparators']),
                  (eligible,design['comparators']),'event roles')
            eligible = evidence['next_eligible']
            for distance, groups in design['choices'].items():
                for group, ids in groups.items():
                    nominees = set(design['eligible'][distance][group])
                    extra = set(design['comparators'][distance][group])
                    check((set(ids),len(ids),nominees & extra),
                          (nominees | extra,len(nominees | extra),set()),'distinct roles')
                    for name in ids:
                        job = f'{prefix}/{group}/{distance}/{name}'
                        p = directory / split / group / distance / (name + '.json')
                        sha = checksum(p)
                        check(sha, evidence['receipts'][str(p.relative_to(root / 'events'))], 'event score file')
                        check(sha, result(job)['sha'], 'event score receipt')
