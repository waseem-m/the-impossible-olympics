"""Development-only decision functions. No fresh-panel loader in this module."""
from statistics import median
import time

from finish_line.data import rows, freeze
from finish_line.selection import balance, delta, split, stats
from tier1.common import read, save, stamp, sha
from .core import AGES, END, BLOCKS, SEEDS, TARGET, TRAIN_STOP, folder, label, jobs_for


def trend(a, b):
    # A candidate must improve on its own half-budget result without offsetting
    # losses on either distance. The final controls need not have improved.
    ordinary = [delta(split(a[n], 'ordinary'), split(b[n], 'ordinary')) for n in (1, 2)]
    hard = [delta(split(a[n], 'hard'), split(b[n], 'hard')) for n in (1, 2)]
    safe = all(x['joint'] >= 20 and x['speed'] >= -.03 and x['f'] >= -.05 for x in ordinary)
    gain = any(x['f'] > 0 for x in ordinary + hard) or any(
        x['speed'] is not None and x['speed'] > 0 for x in ordinary)
    return dict(improves=bool(safe and gain and min(t['f'] for t in hard) > -.10),
                ordinary=ordinary, hard=hard)


def extension(out):
    path = out/'extension.json'
    if path.exists():
        return read(path)
    if (out/'confirmation-lock.json').exists() or any((out/'races').glob('fresh*')):
        raise RuntimeError('Extension decisions must precede confirmation')
    comparisons = {}
    eligible = []
    def dev(i):
        return {n:rows(out,'dev',n,i) for n in (1,2)}
    for p, (_, widths) in BLOCKS.items():
        for w in widths:
            findings = [trend(dev(label(p,w,s,END)), dev(label(p,w,s,END//2))) for s in SEEDS]
            count = sum(r['improves'] for r in findings)
            # Rank by late replication count, then absolute two-distance reliability and speed.
            ids = [label(p,w,s,END) for s in SEEDS]
            results = stats(out,'dev',ids)
            rank = [count] + [median(z) for z in zip(*(balance(results[i]) for i in ids))]
            seconds = []
            for width in (64,w):
                for seed in SEEDS:
                    career = folder(out,p,width,seed,END)
                    packet = read(career/f'cost-{END}.json')
                    if packet['seconds'] is None:
                        raise ValueError('Verify the historical cost interval before making a time-based routing decision')
                    seconds.append(2*packet['seconds'])
            forecast = 1.35*max(seconds) + 7200
            fits = time.time()+forecast <= min(TRAIN_STOP,TARGET)
            comparisons[f'{p}-{w}'] = dict(trends=findings,rank=rank,seconds=forecast,fits=fits)
            if count >= 2 and fits:
                eligible.append((rank,p,w))
    choice = list(max(eligible)[1:]) if eligible else []
    save(path,dict(at=stamp(),source='dev',choices=comparisons,extend=choice))
    return read(path)


def best(out, table, p, w, s):
    ids = [label(p,w,s,a) for a in AGES]
    return max(ids,key=lambda i: quality(out,table,p,i))


def quality(out,table,p,i):
    safe = True
    for n in (1,2):
        learner, ref = [rows(out,'validation',n,j) for j in (i,p)]
        q = delta(split(learner,'ordinary'),split(ref,'ordinary'))
        safe &= (q['joint']>=20 and q['speed']>=-.03 and q['f']>=-.05 and
                 table[i][n]['nominal']['rate']>=table[p][n]['nominal']['rate']-.05)
    return safe, balance(table[i])


def select(out, roster, extension_record):
    path = out/'selection.json'
    if path.exists():
        return read(path)
    selection = {}
    methods = {}
    table = stats(out,'validation',roster)
    for parent, (_,widths) in BLOCKS.items():
        for p,w,s in jobs_for(parent):
            selection[f'{p}-{w}-{s}'] = best(out,table,p,w,s)
        for w in widths:
            ages = {'fixed': END, 'selected': None}
            if extension_record['extend'] == [parent,w]:
                ages['deep'] = END*2
            for mode, age in ages.items():
                pairs = []
                for s in SEEDS:
                    t, c = [label(parent,v,s,age) if age else selection[f'{parent}-{v}-{s}']
                            for v in (w,64)]
                    pairs.append(dict(seed=s,treatment=t,control=c,parent=parent))
                methods[f'{parent}-{w}-{mode}'] = pairs
    # One deployment nominee per parent and width across the same 3 x 7 grid.
    winners = {}
    for p, (_, widths) in BLOCKS.items():
        for w in (64,*widths):
            finalists = [selection[f'{p}-{w}-{s}'] for s in SEEDS]
            winners[f'{p}-{w}'] = max(finalists, key=lambda i: quality(out,table,p,i))
    freeze(path,dict(selected=selection,nominees=winners,methods=methods,
                     extension=sha(out/'extension.json')))
    return read(path)
