"""Independent, unmodified Gymnasium Walker2d-v5 deployment of the locked 20 s policy."""
from pathlib import Path
import numpy as np
import gymnasium as gym

from actors import actor
from protocol import ROOT,digest
from walk import BASE,CENTRE,SCALE,FootSensor
from walker_select import verify
from walker_trials import checkpoint
from steps import Supports
from batch import write_json, records, dump
from results import table, group, avg

KEYS=tuple(range(89301,89331))
CLOCKS=(1000,2500)


def inputs(observation,cfg,t,clock,history,x):
    assert observation.shape==(17,) and 0<=t<clock
    z=np.empty(18,np.float32)
    z[:17]=observation
    z[17]=1.-t/clock
    if cfg.get('scaled',False):
        z=(z-CENTRE)/SCALE
    if 'bonus' in cfg:
        z=np.concatenate((z,np.array(history.observe(x),dtype=np.float32)))
    return z


def play(env,model,cfg,key,clock,parallel=None):
    e=env.unwrapped
    assert env.spec.id=='Walker2d-v5' and env.spec.max_episode_steps==1000 and e.dt==.008
    obs,_=env.reset(seed=key)
    if parallel:
        expected=parallel.reset(seed=key)[0]
    history=Supports()
    monitor=FootSensor(e.model) if 'bonus' in cfg else None
    initial=float(e.data.qpos[0])
    total=effort=verified=0.
    for t in range(1000):
        state=inputs(obs,cfg,t,clock,history,float(e.data.qpos[0])-initial)
        if parallel:
            assert np.array_equal(state,expected)
        u=model(state)
        assert u.shape==(6,) and np.isfinite(u).all() and abs(u).max()<=1
        before=float(e.data.qpos[0])
        obs,r,terminal,timeout,info=env.step(u)
        after,z,theta=e.data.qpos[:3]
        upright=.8<z<2 and -1<theta<1
        cost=.001*float(u.astype(float)@u.astype(float))
        manual=(after-before)/.008+float(upright)-cost
        assert abs(manual-r)<2e-8 and bool(terminal)==(not upright) and bool(timeout)==(t==999)
        total+=r
        effort+=cost
        verified+=manual
        if parallel:
            expected,_,end,_,_=parallel.step(u)
            assert bool(end)==bool(terminal or timeout)
            np.testing.assert_array_equal(parallel.data.qpos,e.data.qpos)
        if monitor:
            gap,fr,fl,_=monitor.read(e.data)
            history.update(gap,fr,fl,after-initial,terminal)
        if terminal or timeout:
            break
    assert np.isclose(verified,total,rtol=0,atol=.00002)
    metres=float(e.data.qpos[0])-initial
    assert abs(metres/.008+t+1-float(terminal)-effort-total)<.00002
    return dict(clock=clock,key=key,steps=t+1,finish=int(timeout and not terminal),metres=metres,
                score=total,ctrl_cost=effort,abs_error=abs(verified-total))


def main():
    spec=verify()
    assert (BASE/'test'/'summary.csv').is_file()
    source,cfg=checkpoint(*spec["chosen"])
    dst=BASE/'gymnasium'
    dst.mkdir(exist_ok=True)
    write_json(dst/'plan.json',dict(policy=digest(source),selection=spec["chosen"],keys=KEYS,clocks=CLOCKS,
             version=gym.__version__,design=digest(ROOT/'design/WALKER_TRANSFER.md')))
    file=dst/'outcomes.csv'
    if not file.exists():
        with gym.make('Walker2d-v5') as env:
            model=actor(source)
            dump(file,[play(env,model,cfg,k,c) for c in CLOCKS for k in KEYS])
    data=records(file)
    assert [(int(r['clock']),int(r['key'])) for r in data]==[(c,k) for c in CLOCKS for k in KEYS]
    summary=[]
    for (clock,),part in group(data,'clock').items():
        scores=[float(r['score']) for r in part]
        summary.append(dict(clock=clock,n=len(part),finished=sum(int(r['finish']) for r in part),
             score=avg(part,'score'),metres=avg(part,'metres'),steps=avg(part,'steps'),
             min=min(scores),max=max(scores),within_sd=np.std(scores,ddof=1)))
    print(table('walker_transfer',summary))


if __name__=='__main__':
    main()

