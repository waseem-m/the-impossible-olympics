"""Frozen development evaluations. All x indices count already completed actions."""
from pathlib import Path
import csv, json, time
import numpy as np
import mujoco as mj
import torch as th
from train import action,build,nets
from arena import Race,H,starts,script,DEFAULT

def load(label,i=512):
    d=Path('runs')/label
    c=json.loads((d/'config.json').read_text())
    m=build(c['camp'],c['seed'],c['k'],c['cost'],c['gamma'],c['strength'])
    m.policy.load_state_dict(th.load(d/f'{i}.pt',weights_only=True))
    m.env.close()
    m.policy.eval()
    if c['camp']=='Blitz':
        assert all(not net[0].weight[:,17:20].any() for net in nets(m.policy))
    return m.policy

def dump(path,rows):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def measure(e,p,seed,tape):
    footids=[e.model.geom(k).id for k in ('bfoot','ffoot','head','torso')]
    o,_=e.reset(seed=seed,options=dict(tape=tape))
    xs=[0.]
    flags=[]
    angles=[]
    for t in range(H):
        o,*_=e.step(action(p,o))
        xs.append(float(e.data.qpos[0]-e.x0))
        angles.append(e.data.qpos[2])
        touching=e.data.contact.geom.flatten()
        flags.append([idx in touching for idx in footids])
    contacts=np.array(flags)
    strikes=(contacts[1:,:2]&~contacts[:-1,:2]).sum(0)
    return np.array(xs),dict(inverted=(np.cos(angles)<0).mean(),rear=strikes[0],
        front=strikes[1],air=(~contacts[:,:2].any(1)).mean(),drag=contacts[:,2:].any(1).mean())

def calibrate(labels):
    rows=[]
    for name in labels:
        p=load(name)
        e=Race()
        for seed,a,b in starts():
            base,stats=measure(e,p,seed,script())
            rows.append(dict(name=name,seed=seed,w=0,metres=base[-1],interval=base[b]-base[a],gap=0.,**stats))
            for j in range(1,4):
                xs,stats=measure(e,p,seed,script(0,j,a,b))
                rows.append(dict(name=name,seed=seed,w=j,metres=xs[-1],interval=xs[b]-xs[a],gap=base[b]-xs[b],**stats))
        e.close()
        for j in range(4):
            r=[x for x in rows if x['name']==name and x['w']==j]
            print(name,j,'medians', {k:round(float(np.median([x[k] for x in r])),3) for k in list(r[0])[3:]},'stuck',sum(x['interval']<1 for x in r))
    dump('runs/calibration.csv',rows)

def effects(f):
    aa,aj,ja,jj=[f[x] for x in ('AA','AJ','JA','JJ')]
    return np.array([((aj-aa)+(jj-ja))/2,((ja-aa)+(jj-aj))/2,(jj-ja)-(aj-aa),jj-aa])

def require_close(x,y,eps=1e-8):
    err=np.max(np.abs(np.asarray(x)-np.asarray(y)))
    if not err<=eps: raise AssertionError((err,eps))
    return float(err)

def asymmetric():
    # Fixture from eight distinct raw records, indexed by donor then recipient.
    f={k:c-s for k,s,c in [('AA',20,12),('AJ',17,14),('JA',22,11),('JJ',15,13)]}
    require_close(effects(f),[7,-1,4,6])
    f['AJ'],f['JA']=f['JA'],f['AJ']
    require_close(effects(f),[-1,7,4,6])
    try: require_close(effects(f),[7,-1,4,6])
    except AssertionError: pass
    else: raise AssertionError('failed to reject transposition')
    for values,col in [([0]*4,3),([1,1,4,4],0),([1,2,1,2],1)]:
        assert effects(dict(zip(('AA','AJ','JA','JJ'),values)))[col]==0

if __name__=='__main__':
    asymmetric()
    calibrate(['earth101','earth102'])
