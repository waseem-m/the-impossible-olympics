"""Factorial frozen-controller test on the two actual foot-friction coefficients."""
import argparse
import hashlib
from multiprocessing import get_context
import numpy as np

from actors import actor
from leg_policy import load_pair
from partner_policy import paired
from pilots import reset_key
from protocol import ROOT, digest
from walk import BASE, environment, trial
from walker_trials import checkpoint,rollout,describe
from walker_select import REFERENCES,verify
from batch import dump, records, write_json
from results import table

SPECS=REFERENCES+(("stability/scaled_6",288),("stability/scaled_3",480))
KEYS=tuple(range(89401,89431))
CELLS=(('original',.9,1.9),('equal_high',1.9,1.9),('equal_low',.9,.9),('reversed',1.9,.9))
TARGETS=('finish','goal','metres','changes','sustained','right_bw','left_bw')
STORE=BASE/'grip'


def friction(model):
    return tuple(float(model.geom(s).friction[0]) for s in ('foot_geom','foot_left_geom'))


def change(m,r,l):
    assert friction(m)==(.9,1.9)
    expected=m.geom_friction.copy()
    for k,mu in [('foot_geom',r),('foot_left_geom',l)]:
        m.geom(k).friction[0]=mu
        expected[m.geom(k).id,0]=mu
    assert np.array_equal(m.geom_friction,expected)
    assert friction(m)==(r,l)


def exchange():
    fn=load_pair(checkpoint('shared',256)[0])
    rng=np.random.default_rng(414)
    def swap(x):
        return np.r_[x[:2],x[5:8],x[2:5],x[8:11],x[14:17],x[11:14],x[17:]]
    errors=[]
    for _ in range(200):
        x=rng.normal(size=18).astype(np.float32)
        assert np.array_equal(swap(swap(x)),x)
        a,b=fn(x).reshape(2,3)
        np.testing.assert_allclose(fn(swap(x)),np.r_[b,a],atol=1e-6,rtol=0.)
        y=(x+swap(x))/2
        p,q=fn(y).reshape(2,3)
        errors.append(abs(p-q).max())
        np.testing.assert_allclose(p,q,atol=1e-6,rtol=0.)
    print('Maximum equal-view command deviation',max(errors),flush=True)


def run_one(job):
    name,step,key=job
    path,cfg=checkpoint(name,step)
    fn=(load_pair if name=='shared' else paired if name in ('noise1','noise2') else actor)(path)
    ids=set()
    rows=[]
    for cell,r,l in CELLS:
        env=environment(cfg)
        change(env.model,r,l)
        obs,_=env.reset(seed=reset_key("walker2d",key))
        fingerprint=hashlib.sha256(np.r_[env.data.qpos,env.data.qvel,obs,fn(obs)].tobytes()).hexdigest()
        ids.add(fingerprint)
        data=trial(fn,cfg,key,detail=True,custom_env=env)
        if cell=='original':
            control=rollout(job)
            assert data=={k:control[k] for k in data}
        rows.append(dict(name=name,round=step,case=cell,right=r,left=l,digest=fingerprint,**data))
    assert len(ids)==1
    return rows


def collect(folder,specs,n):
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(name,i,key) for name,i in specs for key in KEYS]
    write_json(folder/'spec.json',dict(specs=specs,cells=CELLS,keys=KEYS,
                hashes=[digest(checkpoint(*spec)[0]) for spec in specs],plan=digest(ROOT/'design/FOOT_GRIP.md')))
    file=folder/'data.csv'
    if not file.exists():
        with get_context('fork').Pool(n) as pool:
            results=[]
            for i,row in enumerate(pool.imap(run_one,jobs,chunksize=2),1):
                results.append(row)
                if i%10==0:
                    print('Verified friction panel',i,'of',len(jobs),'starts including controls',flush=True)
        dump(file,[item for row in results for item in row])
    data=records(file)
    assert [(r["name"],int(r["round"]),int(r["key"]),r["case"]) for r in data]==[
        (a,b,k,c[0]) for a,b,k in jobs for c in CELLS]
    return data


def analyze(specs,data):
    summary=[]
    for name,step in specs:
        subset=[r for r in data if r['name']==name and int(r['round'])==step]
        sources={r["key"]:r for r in subset if r["case"]=="original"}
        for case,R,L in CELLS:
            rows=[r for r in subset if r["case"]==case]
            assert len(rows)==len(sources)==len(KEYS)
            assert all(r["digest"]==sources[r["key"]]["digest"] for r in rows)
            diff={k:np.array([float(r[k])-float(sources[r['key']][k]) for r in rows]) for k in TARGETS}
            summary.append(dict(name=name,round=step,case=case,right=R,left=L,**describe(rows),
                  **{'gap_'+k:d.mean() for k,d in diff.items()},
                  new_finish=int(sum(diff['finish']>0)),lost_finish=int(sum(diff['finish']<0))))
    table('grip',summary)
    for r in summary:
        print(r['name'],r['case'],round(r['finish']*30),round(r['goal']*30),round(r['metres'],2),r['median_changes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-j',type=int,default=3)
    parser.add_argument('--early',action='store_true')
    flags=parser.parse_args()
    exchange()
    specs=SPECS
    data=collect(STORE/'early',SPECS,flags.j)
    if not flags.early:
        assert (BASE/'test'/'summary.csv').exists()
        pick=tuple(verify()['chosen'])
        if pick not in specs:
            specs+=(pick,)
            data+=collect(STORE/'final',[pick],flags.j)
    analyze(specs,data)

