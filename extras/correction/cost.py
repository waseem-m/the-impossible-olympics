"""Add complete committed spans, including a yield within one scheduled increment."""
import json

def interval(path,end):
    prev=max([0]+[int(p.stem[5:]) for p in path.glob('cost-*.json') if int(p.stem[5:])<end])
    age=end
    seconds=0.
    while age>prev:
        if (path/'unknown-time'/f'{age}.json').exists():return prev,None
        row=json.loads((path/'segments'/f'{age}.json').read_text())
        if not prev<=row['started_age']<age==row['age'] or row['seconds']<0:
            raise ValueError('noncontiguous cost record')
        seconds+=row['seconds']
        age=row['started_age']
    return prev,seconds
