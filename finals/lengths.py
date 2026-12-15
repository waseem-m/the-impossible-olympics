"""Live clock check for the frozen roster. A separate demonstration diagnostic."""
import argparse
import hashlib
from multiprocessing import get_context
import numpy as np

from actors import actor
from batch import dump,read,records,write_json
from lineup import has_cats, has_walk, cat, walk_manifest, ROSTER, receive
from meet import Lane, PilotLane, create, Plan, LIVE_LENGTHS
from race20 import Race20
from protocol import DATA, ROOT, CAMPS, digest
from results import table
from walk import trial

KEYS=tuple(range(89501,89521))
HERE=DATA/'lengths'


def state(lane):
    return hashlib.sha256(np.r_[lane.d.qpos,lane.d.qvel].tobytes()).hexdigest()


def short_cat(key,name):
    e=Race20(name,101,0)
    run=actor(cat(name))
    try:
        o,_=e.reset(seed=key,options={'tape':np.zeros(400,int)})
        inv=0
        for _ in range(400):
            o,_,done,_,_=e.step(run(o))
            inv+=int(np.cos(e.data.qpos[2])<0)
        assert done
        return e.last[2],inv
    finally:
        e.close()


def measure(param):
    name,key,seconds=param
    first=None
    if name=='Biped':
        lane=PilotLane(create("Biped",key,False,seconds),'final')
        assert lane.show_gait
        steps=125*seconds
        assert lane.e.limit==steps
        initial=state(lane)
        first_obs=lane.ob.copy()
        for t in range(steps):
            if t==0:
                assert first_obs[17]==1
            lane.step(t)
            if t==2499:
                first=dict(first20_m=lane.x,first20=int(not lane.fallen))
        survival=lane.e.t*lane.e.dt
        changes=lane.leads.changes
        if seconds==20:
            policy=actor(receive(2,False))
            reference=trial(policy,walk_manifest()['cfg'],key)
            assert (reference['finish'],reference['metres'],reference['changes'])==(
                  int(not lane.fallen),lane.x,changes)
        extra=dict(survival=survival,changes=changes,finish=int(not lane.fallen),inversion='')
    else:
        who=CAMPS.index(name)
        lane=Lane(Plan('Qualifier',key,key,seconds=seconds))
        initial=state(lane)
        inv=0
        for t in range(lane.decisions):
            lane.decide(t,0,100,who)
            for j in range(5):
                lane.step(5*t+j)
            if t==399:
                first=dict(first20_m=lane.x,first20='')
            inv+=int(np.cos(lane.d.qpos[2])<0)
        if seconds==20:
            assert short_cat(key,name)==(lane.x,inv)
        extra=dict(survival='',changes='',finish='',inversion=inv/lane.decisions)
    assert np.isfinite(lane.x)
    result=dict(name=name,key=key,seconds=seconds,start=initial,metres=lane.x,
                trace=lane.digest.hexdigest(),**extra,**first)
    lane.close()
    return result


def main(n):
    assert (DATA/'walk/test/results.csv').is_file() and has_walk() and has_cats()
    HERE.mkdir(exist_ok=True)
    names=(*CAMPS,'Biped')
    tasks=[(s,k,d) for k in KEYS for s in names for d in LIVE_LENGTHS]
    write_json(HERE/'panel.json',dict(names=names,keys=KEYS,durations=LIVE_LENGTHS,
        plan=digest(ROOT/'design/LENGTHS.md'),roster={s:digest(ROSTER/(s+'.json')) for s in ('walker','cats')}))
    dest=HERE/'lanes.csv'
    if not dest.exists():
        with get_context('fork').Pool(n) as pool:
            data=pool.map(measure,tasks,chunksize=1)
        dump(dest,data)
    rows=records(dest)
    assert [(r['name'],int(r['key']),int(r['seconds'])) for r in rows]==tasks
    for k in KEYS:
        for group in (CAMPS,('Biped',)):
            assert len({r['start'] for r in rows if r['name'] in group and int(r['key'])==k})==1
    coll=[]
    for name in names:
        for seconds in LIVE_LENGTHS:
            cases=[r for r in rows if r['name']==name and int(r['seconds'])==seconds]
            assert len(cases)==len(KEYS)
            def reduce(key,fn=np.mean):
                vals=[float(r[key]) for r in cases if r[key]!='']
                return fn(vals) if vals else ''
            coll.append(dict(name=name,seconds=seconds,n=len(cases),finish=reduce('finish',sum),
                through_20s=reduce('first20',sum),first20_m=reduce('first20_m'),
                metres=reduce('metres'),survival=reduce('survival'),changes=reduce('changes',np.median),
                inverted_fraction=reduce('inversion')))
    table('lengths',coll)
    for r in coll:
        print(r['name'],r['seconds'],round(r['metres'],2),'m',r['finish'],r['through_20s'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j',type=int,default=3)
    main(p.parse_args().j)

