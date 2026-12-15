"""Account for training work, distinct from evaluation, intermediate saves and tests."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'evidence'
OUT=ROOT/'generated'/'tables'
EXPECTED=dict(grid=16,advance=8,study=24,replication=32,
              screen=32,compare=20,cadence=13,components=20,mc_extension=27,
              noise=10,credit=27,endurance=9,walk=59)
# Walk includes 8 input/rate trials, 6 step trials, 6 continuations, 3 upright
# continuations, 4 independent repeats, 8 time-window trials and 8 paired replays
# of the two-stage recipe (8 bases and 16 rate continuations).


def parse(file):
    return json.loads(file.read_text(encoding='utf8'))


def write(key,records):
    path=OUT/(key+'.csv')
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def entry(folder):
    rel=folder.relative_to(SRC)
    phase=rel.parts[0]
    assert phase in EXPECTED
    done,cfg=[parse(folder/(k+'.json')) for k in ('done','config')]
    start=int(done.get('offset',0))
    if phase=='walk':
        meta,opts=cfg['cfg'],cfg['args']
        parent=meta.get('parent','')
        prior=int(meta.get('prior',0))
        rounds=meta['rounds']
        rate=meta['lr']
        seed=meta['seed']
        size=2048
        method,camp='PPO','Biped'
        log=folder/'monitor.csv'
    else:
        parent='grid' if phase=='advance' else ''
        prior=start
        rounds=done['rounds']
        rate=cfg['rate']
        seed=cfg['seed']
        opts=cfg['settings'] if phase=='endurance' else cfg
        size=2400 if phase=='endurance' else 1536
        method=cfg.get('method','PPO')
        camp=cfg['camp']
        log=folder/'metrics.csv'
    batch=opts['batch_size']
    epochs=opts['n_epochs']
    assert size%batch==0
    updates=epochs*(size//batch)
    samples=(rounds-start)*size
    count=start
    with log.open(newline='') as file:
        for r in csv.DictReader(file):
            count+=1
            assert int(r['round'])==count and int(r['steps'])==size*count,rel
            if 'optimizer' in r:
                assert int(r['optimizer'])==count*updates
    assert count==rounds and samples>0
    if 'steps' in done:
        assert int(done['steps'])==samples
    endpoint=folder/(str(rounds)+'.pt')
    assert endpoint.is_file(),endpoint
    return dict(phase=phase,path=str(rel),camp=camp,seed=seed,method=method,rate=rate,
                prior_run=parent,prior_rounds=prior,rounds_added=rounds-start,
                samples_per_round=size,decisions=samples,updates=updates*(rounds-start),
                cpu_seconds=done.get('cpu',''),wall_seconds=done['wall'],
                sha256=hashlib.sha256(endpoint.read_bytes()).hexdigest())


def summarize(data):
    groups=[]
    counts=Counter(r['phase'] for r in data)
    for k in [*EXPECTED,'all']:
        parts=[r for r in data if r['phase']==k or k=='all']
        if parts:
            groups.append(dict(stage=k,segments=len(parts),decisions=sum(r['decisions'] for r in parts),
                               updates=sum(r['updates'] for r in parts),
                               summed_worker_hours=sum(r['wall_seconds'] for r in parts)/3600))
    return groups,counts


def main(available=False):
    data=[entry(f.parent) for f in sorted(SRC.rglob('done.json'))]
    groups,counts=summarize(data)
    if not available:
        assert counts==EXPECTED,(counts,EXPECTED)
        assert {p.parent for p in SRC.rglob('config.json') if (p.parent/'metrics.csv').exists() or
                (p.parent/'monitor.csv').exists()}=={SRC/r['path'] for r in data}
        write('ledger',data)
        write('compute',groups)
    print('Training segments',counts)
    print(groups[-1])
    if available:
        print('In progress. No files written.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--available',action='store_true')
    main(p.parse_args().available)

