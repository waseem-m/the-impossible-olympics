"""Track every biped family through selection without filling in missing test outcomes."""
import json
from batch import records
from protocol import ROOT
from results import table
from walker_select import verify, BASE, FAMILIES


def collect():
    freeze=verify()
    chosen=tuple(freeze['chosen'])
    tested={tuple(r) for r in freeze['test']}
    validated={tuple(r) for group in freeze['validation'].values() for r in group}
    assert chosen in tested & validated
    groups={}
    for n,path in ((100,BASE/'confirmation/summary.csv'),(101,BASE/'test/summary.csv')):
        groups[n]={(r['name'],int(r['round'])):r for r in records(path)}
    rows=[]
    for family in FAMILIES:
        screen=ROOT/'generated/tables'/('walker_'+family+'.csv')
        validate=BASE/('validate_'+family)/'summary.csv'
        first={(r['name'],int(r['round'])):r for r in records(screen)}
        second={(r['name'],int(r['round'])):r for r in records(validate)}
        for key,r in sorted(first.items()):
            name,i=key
            meta=json.loads((BASE/name/'config.json').read_text())['cfg']
            row=dict(family=family,name=name,seed=meta['seed'],parent=meta.get('parent',''),
                     epoch=i,rounds_with_parent=i+meta.get('prior',0),chosen=int(key==chosen),
                     eligible=int(key in validated),tested=int(key in tested))
            for label,item,expected in (('screen',r,5),('validate',second.get(key),30),
                    ('confirm',groups[100].get(key),100),('test',groups[101].get(key),100)):
                if item is not None:
                    assert int(item['n'])==expected
                for k in ('finish','goal'):
                    row[label+'_'+k]=round(expected*float(item[k])) if item else ''
                row[label+'_m']=item['metres'] if item else ''
            rows.append(row)
    assert len({r['name'] for r in rows})==35
    assert sum(r['validate_goal']!='' for r in rows)==70
    assert sum(r['eligible'] for r in rows)==14
    assert sum(r['tested'] for r in rows)==9
    assert sum(r['chosen'] for r in rows)==1
    assert all(not r['tested'] or r['eligible'] for r in rows)
    table('selection',rows)
    for r in rows:
        if r['tested']:
            print(r['name'],r['epoch'],*[r[t+'_goal'] for t in ('screen','validate','confirm','test')])


if __name__=='__main__':
    collect()
