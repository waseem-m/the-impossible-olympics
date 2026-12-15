"""Diagnostic descriptions of every athlete, including the selected inversion example."""
import argparse
from pathlib import Path
import numpy as np

from protocol import CAMPS, DATA, ROOT, SEEDS, starts, check
from replicate import PAIRS,new_bank
from batch import records,read
from results import profile,table,reduce_rows,unique,TABLES
from evaluate import require_close

METRICS=['metres','inverted','at_least_half','any_inversion','body','foot_free','front','rear','bounded']


def analyze(fresh=False):
    seeds=PAIRS if fresh else SEEDS['study']
    source=DATA/'replication' if fresh else DATA
    bank=new_bank() if fresh else starts('study')
    prefix='repeat_' if fresh else ''
    all_cases=[]
    teams=CAMPS[1:] if fresh else CAMPS
    for s in seeds:
        path=source/'analysis'/str(s)/'races.csv'
        data=records(path)
        index=unique(data,'start','track','camp')
        for team in teams:
            for k,a,b in bank:
                for label,codes in [('earth',['000']),('surprise',['010','020','030']),('reverse',['101','202','303']),
                                     ('altered',['111','222','333'])]:
                    for code in codes:
                        row=index[str(k),code,team[0]]
                        assert int(row['seed'])==s
                        inverted=float(row['inverted_s'])
                        assert 0<=inverted<=12.8
                        values=dict(seed=s,team=team,race=label,metres=float(row['finish']),
                            inverted=inverted,at_least_half=int(inverted>=6.4),any_inversion=int(inverted>0),
                            body=float(row['drag_s']),foot_free=float(row['air_s']),front=float(row['front']),
                            rear=float(row['rear']),bounded=float(row['bounded']))
                        all_cases.append(values)
    assert len(all_cases)==len(teams)*len(seeds)*len(bank)*10
    means=table(prefix+'posture_seed',reduce_rows(all_cases,['seed','team','race'],METRICS))
    table(prefix+'posture_summary',profile(means,['team','race'],METRICS))
    surprises=[r for r in means if r['race']=='surprise']
    if not fresh:
        top=max(surprises,key=lambda row:row['inverted'])
        assert top['seed']==40091 and top['team']=='Atlas'
        print('Selected case, descriptive only',top)
    totals=unique(records(TABLES/(prefix+'pairs.csv' if fresh else 'seed_event.csv')),'seed','event','cut')
    for r in surprises:
        require_close(r['metres'],float(totals[str(r["seed"]),'All','finish'][r["team"]]))
    print('Mean time outside upright range (s)',[(team,round(np.mean([r['inverted'] for r in surprises if r['team']==team]),3)) for team in teams])


if __name__=='__main__':
    check()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--early',action='store_true')
    args=p.parse_args()
    analyze(False)
    if not args.early:
        analyze(True)

