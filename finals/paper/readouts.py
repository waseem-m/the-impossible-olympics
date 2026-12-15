"""Read the ordinary CSVs without losing leading zeros in race scripts."""
import csv, json, statistics, math
from functools import lru_cache
from layout import ROOT

@lru_cache(None)
def read(name):
    buf=ROOT/name if '/' in name else ROOT/'generated/tables'/(name+'.csv')
    with buf.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def get(name,/,**keys):
    return [r for r in read(name) if all(r[k]==str(v) for k,v in keys.items())]


def one(name,/,**keys):
    rows=get(name,**keys)
    assert len(rows)==1,(name,keys,len(rows))
    return rows[0]


def mean(rows,k):
    return statistics.mean(float(r[k]) for r in rows)


def f(value,n=2,sign=False):
    v=float(value)
    if round(v,n)==0:
        v=0
    return (format(v,('+' if sign else '')+'.%df'%n)).replace('-','−')


def span(r,n=2):
    return f(r['min'],n)+' to '+f(r['max'],n)


def lines(source,key,legend,metric='score'):
    x=sorted(set(int(r['round']) for r in read(source)))
    return [['Round']+list(legend.values())]+[[i]+[float(one(source,round=i,**{key:spec})[metric])
                                                    for spec in legend] for i in x]


def fixed(label,key,value,tolerance=.00051):
    observed=float(key)
    assert abs(observed-value)<tolerance,(label,observed,value)

