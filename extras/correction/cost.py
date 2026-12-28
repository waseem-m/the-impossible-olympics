"""Add complete committed spans, including a yield within one scheduled increment."""
import json,math
from .journal import span
from .provenance import digest

def interval(path,end):
    prev=max([0]+[int(p.stem[5:]) for p in path.glob('cost-*.json') if int(p.stem[5:])<end])
    job=path/'job.json'
    spec=digest(json.loads(job.read_bytes())) if job.is_file() else None
    age=end
    seconds=0.
    while age>prev:
        if (path/'unknown-time'/f'{age}.json').exists():return prev,None
        proof=span(path,age,spec)
        if spec and not proof:return prev,None
        row=json.loads((path/'segments'/f'{age}.json').read_text())
        if not prev<=row['started_age']<age==row['age'] or not math.isfinite(row['seconds']) or row['seconds']<0 or row.get('increment',age-row['started_age'])!=age-row['started_age']:
            raise ValueError('noncontiguous cost record')
        seconds+=row['seconds']
        age=row['started_age']
    return prev,seconds

def decision_cost():
    from .contracts import START,RUNS,crit
    from .provenance import OUT,check,checksum
    inputs={}
    for parent,width,seed in RUNS:
        key=crit(parent,width,seed)[0]+'/'+str(seed)
        path=OUT/'common/training'/key
        f=path/f'cost-{START}.json'
        if not f.exists():return None
        row=json.loads(f.read_bytes())
        origin,seconds=interval(path,START)
        if seconds is None:raise ValueError('unverified time '+key)
        check((row['age'],row['from_age'],row['seconds']),(START,origin,seconds),'timing '+key)
        inputs[key]=checksum(f)
    return digest(inputs)
