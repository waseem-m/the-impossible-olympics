"""Fresh scenarios for the entire locked roster. Keep policy and seed inference separate."""
from collections import defaultdict
from statistics import mean

from finish_line import data, selection
from finish_line.confirm import comparison, pvalues, holm
from finish_line.pool import tick
from fixed_race.report import ci, metric
from tier1.common import read, save, sha, stamp
from .core import OLD, STAGES, cases, verify_rows


def lock(out, roster, nominations):
    if (out/'confirmation-lock.json').exists():
        seal = read(out/'confirmation-lock.json')
        for tag in ('protocol','selection','extension'):
            assert seal[tag] == sha(out/f'{tag}.json')
        return seal
    assert nominations["extension"] == sha(out/"extension.json")
    assert not any((out/'races').glob('fresh*'))
    # Only pre-confirmation identities from the previous investigation.
    prior = read(OLD/'shortlist.json')
    groups = nominations['methods']
    ids = sorted({pair[k] for pairs in groups.values() for pair in pairs
                  for k in ('parent','treatment','control')})
    records = {i:roster[i] for i in ids}
    seen = {data.identity(r):i for i,r in records.items()}
    references = set()
    for i in sorted(set(prior['selection']['names']) | {'Living','Fast','Living2','Mix2','Geometry','Wide'}):
        r = prior['records'][i]
        key = seen.setdefault(data.identity(r), i)
        references.add(key)
        records.setdefault(key, r)
    identities = {i:data.identity(r) for i,r in records.items()}
    assert len(identities)==len(set(identities.values()))
    seal = dict(at=stamp(), references=sorted(references), records=records, identities=identities,
                methods=groups, nominees=nominations.get('nominees',{}), extension=sha(out/'extension.json'), protocol=sha(out/'protocol.json'),
                selection=sha(out/'selection.json'), previous_shortlist=sha(OLD/'shortlist.json'),
                keys={t:[q['key'] for q in cases(t,1)] for t in STAGES})
    save(out/'confirmation-lock.json',seal)
    return seal


BLOCK_SIZE=176

def combined(xs):
    return dict(metric(xs), completion_ci=ci([int(r['finish']) for r in xs]),
                speed_ci=ci([r['distance']/r['time'] for r in xs if r['finish']]))


def summary(cmp):
    q = cmp['ordinary']
    h=cmp['hard']
    return dict(finish=q['finish_change'], paired_speed=q['relative_speed'] if q['joint']>=20 else None,
                jointly=q['joint'],pace_supported=q['joint']>=20, hard_jointly=h['joint'],
                hard_pace_supported=h['joint']>=20, hard_warning=cmp['hard_warning'],
                hard=h['finish_change'],hard_speed=h['relative_speed'] if h['joint']>=20 else None,
                practical=cmp['practical'], strict=cmp['strict'], retained=cmp['retained'])


def assess(out, seal, *, verify=verify_rows):
    if (out/'verdict.json').exists():
        return
    records = seal['records']
    manifest, evidence, table = {}, {}, {}
    for i,r in records.items():
        tick()
        evidence[i], table[i] = {}, {}
        for n in (1,2):
            xs = []
            for stage in STAGES:
                xs.extend(verify(out,stage,n,i,r))
                path = data.receipt(out,stage,n,i)
                manifest[str(path.relative_to(out))] = sha(path)
            assert len(xs) == len({q['key'] for q in xs}) == 3*BLOCK_SIZE
            evidence[i][n] = xs
            table[i][n] = {t:combined(selection.split(xs,t)) for t in data.TIERS}
    data.freeze(out/'confirmed-receipts.json',manifest)
    pairs = {}
    tests = {}
    def compare(i,j):
        if j not in pairs.setdefault(i,{}):
            a,b = evidence[i],evidence[j]
            result = {}
            for n in (1,2):
                result[n] = comparison(a[n],b[n])
                for endpoint,p in zip(('completion','speed'),pvalues(a[n],b[n])):
                    tests[i,j,n,endpoint] = p
            pairs[i][j] = result
        return pairs[i][j]

    refs = {i:table[i] for i in seal['references']}
    old = {n:selection.frontier(refs,n) for n in (1,2)}
    new = {n:selection.frontier(table,n) for n in (1,2)}
    targets = defaultdict(set)
    groups = {}
    for name, block in seal['methods'].items():
        group = []
        for row in block:
            i,j,p = (row[k] for k in ('treatment','control','parent'))
            targets[i].add(j)
            group.append(dict(row, vs_control={n:summary(q) for n,q in compare(i,j).items()},
                              vs_parent={n:summary(q) for n,q in compare(i,p).items()},
                              control_vs_parent={n:summary(q) for n,q in compare(j,p).items()}))
        means = {}
        for n in (1,2):
            means[n] = {}
            for k in ('finish','paired_speed','hard','hard_speed'):
                xs = [r['vs_control'][n][k] for r in group]
                means[n][k] = dict(values=xs,contributors=sum(v is not None for v in xs),mean=mean(xs) if len(xs)==3 and None not in xs else None)
        groups[name] = dict(paired_seeds=group, seed_means=means)
    deployments = {}
    for key,i in seal['nominees'].items():
        family,width = key.split('-')
        if width=='64':
            continue
        j = seal['nominees'][family+'-64']
        deployments[key] = dict(candidate=i, best64=j,
                                contrast={n:summary(q) for n,q in compare(i,j).items()})
    historical_deployments=deployments
    if 'deployment' in seal:
        deployments={}
        for key,i in seal['deployment'].items():
            family,width=key.split('-')
            if width=='64':continue
            j=seal['deployment'][family+'-64']
            deployments[key]=dict(candidate=i,best64=j,contrast=None if not i or not j else
                                  {n:summary(q) for n,q in compare(i,j).items()})
    # Follow-ups can include new control athletes and paired start/end contrasts.
    for i,j in seal.get('endpoints', {}).items():
        targets.setdefault(i,set())
        compare(i,j)
    if seal.get('endpoints'):
        for i in records.keys() - refs.keys():
            targets.setdefault(i,set())
    # Predefined family of direct comparisons. No post-test choice of historical references.
    for i in targets:
        tick()
        for j in refs:
            if j!=i:
                compare(i,j)
    adjusted = holm(tests)
    for i,by_ref in pairs.items():
        for j,by_n in by_ref.items():
            for n,q in by_n.items():
                q['holm'] = {e:adjusted[i,j,n,e] for e in ('completion','speed')}

    def supported(q, adj):
        x = q['ordinary']
        if not q['practical'] or x['joint']<20 or not x.get('pace_ci'):
            return False
        # With a positive completion bound, practical_pair implies a safe pace.
        rate = x['finish_ci'][0] > 0 and adj['completion'] < .05
        speed = x['pace_ci'][0] > 0 and x['finish_ci'][0] >= -.05 and adj['speed'] < .05
        return bool(q['practical'] and (rate or speed))

    claims = {}
    for i,controls in targets.items():
        tick()
        wins = sorted(j for j,by_n in pairs[i].items() if all(supported(q,q['holm']) for q in by_n.values()))
        # A qualified choice can be the unmodified parent. It remains in
        # paired policy comparisons but is never a new deployment claim.
        if 'base_id' not in records[i]:
            if i not in refs:raise ValueError('missing policy ancestry')
            continue
        parent = records[i]['base_id']
        front = {}
        for n in (1,2):
            unique = all(selection.point(table[i][n]) != selection.point(table[j][n]) for j in old[n])
            displaced = [j for j in old[n] if selection.dominates(selection.point(table[i][n]),
                                                                  selection.point(table[j][n]))]
            front[n] = dict(observed_extension=i in new[n] and unique, displaced=sorted(displaced),
                            strict_supported=sorted(j for j in displaced if pairs[i][j][n]['strict']
                                and supported(pairs[i][j][n],pairs[i][j][n]['holm'])))
        # A winner must withstand every competitor and distance, including other new candidates.
        overall = all(i in new[n] for n in (1,2)) and (set(refs)-{i}).issubset(wins)
        if overall:
            for j in records:
                if j == i:
                    continue
                for n,q in compare(i,j).items():
                    adj = {e:min(1.,p*4*len(records)*(len(records)-1))
                           for e,p in zip(('completion','speed'),pvalues(evidence[i][n],evidence[j][n]))}
                    q['champion_adjusted'] = adj
                    overall &= supported(q,adj)
        claims[i] = dict(parent=parent, parent_gain=parent in wins, beats_control=sorted(controls & set(wins)),
                         supported_wins=wins, frontier=front, champion=overall)
    from correction.qualification import authorize
    authorize(claims,seal)
    save(out/'verdict.json',dict(at=stamp(),registered_deployments=historical_deployments,primary=seal.get('primary','Mix2-128-fixed'),groups=groups,
         deployments=deployments,metrics=table,claims=claims,pairs=pairs,previous={n:sorted(v) for n,v in old.items()},
         frontier={n:sorted(v) for n,v in new.items()},manifest=sha(out/'confirmed-receipts.json')))
