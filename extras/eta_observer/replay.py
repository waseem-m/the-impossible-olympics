"""Replay immutable observer observations on copies, with no production mounts."""
import json
from pathlib import Path
from . import accuracy, capacity, observe


def replay(history, samples, statuses):
    """Use only already-issued rows and measurements available by each origin.

    The original schedules did not archive whole worker graphs. Never synthesize
    a new historical graph or infer a completion from an earlier model's ETA.
    """
    if not history or not statuses:
        raise ValueError('Missing historical record')
    prefix=[]
    observed=[]
    snapshots=[]
    j=k=0
    origins=0
    first=None
    for row in history:
        t=row.get('issued_at',row['at'])
        if t<row['at'] or row['asof']>t or prefix and prefix[-1].get('issued_at',prefix[-1]['at'])>=t:
            raise ValueError('Out-of-order issue')
        while j<len(samples) and samples[j]['at']<=t:
            observed.append(samples[j])
            j+=1
        while k<len(statuses) and statuses[k]['at']<=row['asof']:
            snapshots.append(statuses[k])
            k+=1
        if not snapshots or snapshots[-1]['at']!=row['asof']:
            raise ValueError('No matching original status')
        if snapshots[-1]['decisions']!=row['decisions']:
            raise ValueError('Mismatched observed training')
        bound=capacity.private_completion(observed,prefix+[row],t)
        if bound and bound>t:
            raise ValueError('Future information')
        if bound and not first:
            first=bound
        prefix.append(row)
        origins+=1
    scores=accuracy.backtest(snapshots,prefix)
    revisions=accuracy.concurrent(prefix,observed,t,snapshots)
    for stage,record in scores['milestones'].items():
        if sum(r['milestones'][stage]['n'] for r in revisions.values())!=record['n']:
            raise ValueError('Origin reconciliation failed')
    return dict(issues=origins,samples=j,statuses=k,through=t,private_by=first,
                training_end=scores['training_complete_at'],split=scores['split'],
                prospective=scores['prospective_matched'],milestones=scores['milestones'],
                revisions={key:value['milestones'] for key,value in revisions.items()})


if __name__=='__main__':
    root=Path('/archive')
    result=replay(*(observe.lines(root/f,16*observe.MiB) for f in
        ('forecast.jsonl','capacity-samples.jsonl','status-history.jsonl')))
    print(json.dumps(result,separators=(',',':'),allow_nan=False))
