"""Validate the *entire* input panel for each entrant before comparing outcomes."""
from collections import Counter
from dataclasses import asdict
from .provenance import check, digest


def support(rows, plan, shared, course=None):
    def identity(row):
        return tuple(row.get(k) for k in ('key', 'panel', 'case', 'tier', 'repeats'))

    check(Counter(map(identity, rows)), Counter(map(identity, plan)), 'registered starts per athlete')
    for row in rows:
        key = identity(row)
        if row['start'] is None or row['physics'] is None:
            raise ValueError('missing start or physical fingerprint')
        if course and key not in shared:
            from fixed_race import lengths, courses
            body, sport, card = course
            check(row['distance'], card['line'], 'course distance')
            args = (row['tier'], card['easy'], None, None, card.get('repeats', row.get('repeats', 1)))
            if sport == 'running':
                template = lengths.running(row['key'], *args)
                sections = [asdict(s) for s in courses.sections(template, card['line'])]
                check(row['sections'], sections, 'registered physical sections')
            else:
                layout = lengths.hurdles(row['key'], body, *args)
                check(digest(row['layout']), digest(layout), 'registered hurdle layout')
        inputs = (row['start'], row['physics'], row.get('distance'), row.get('layout'),
                  row.get('sections'), row.get('tape'))
        check(shared.setdefault(key, inputs), inputs, 'matched reset, physics and course')


def plan_for(group):
    from tier1.obstacles import PANEL
    if group['mode'] == 'wide':
        lo = group['first']
        return [dict(key=k, case=c) for k in range(lo, lo + group['count']//len(PANEL)) for c in PANEL]
    if group['mode'] == 'reset':
        return [dict(key=k, panel=c) for k in group['keys'] for c in PANEL]
    if group['cases'] == 'geometry':
        from fixed_race.study import cases
        return cases('validation', (('ordinary', 36), ('hard', 12)), offset=700)
    return group['cases']
