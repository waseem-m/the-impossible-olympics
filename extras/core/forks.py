"""Paired stay/change tests. Reference handoffs never restore state."""
import hashlib, json, time
from pathlib import Path
import numpy as np
import mujoco as mj
from arena import H,DEFAULT,Race,script,starts
from train import action
from evaluate import asymmetric,load,effects,require_close,dump,measure

MASK=mj.mjtState.mjSTATE_INTEGRATION
def state(e):
    q=np.empty(mj.mj_stateSize(e.model,MASK))
    mj.mj_getState(e.model,e.data,q,MASK)
    return q

def prefix(e,p,seed,u,a):
    # No random draws after reset. All mutable model inputs derive from u and fixed strengths.
    o,_=e.reset(seed=seed,options=dict(tape=script(u,u)))
    for t in range(a):
        o,*_=e.step(action(p,o))
    return state(e)

def restore(e,q,a,tape):
    e.t=a
    e.tape=tape
    e.applied[:a]=tape[:a]
    e.world(tape[a])
    mj.mj_setState(e.model,e.data,q,MASK)
    mj.mj_forward(e.model,e.data)
    e.x0=e.data.qpos[0]
    e.start=np.r_[e.data.qpos,e.data.qvel]  # continuation origin for terminal bookkeeping
    require_close(state(e),q)

def fork(e,q,p,a,tape):
    restore(e,q,a,tape)
    steps=[q]
    cmds=[]
    o=e.obs()
    for t in range(a,H):
        assert e.w==tape[t]
        cmd=action(p,o)
        cmds.append(cmd)
        o,*_=e.step(cmd)
        steps.append(state(e))
    return np.array(steps),np.array(cmds)

def handoff(e,donor,recipient,seed,u,v,a,b):
    # Independent reset path, direct reapplication of scheduled physics before inference.
    e.reset(seed=seed,options=dict(tape=np.full(256,u)))
    qs=[];us=[]
    for t in range(256):
        w=v if a<=t<b else u
        if w!=e.w: e.world(w)
        if t<255: e.tape[t+1]=w
        controller=donor if t<a else recipient
        cmd=controller.predict(e.obs(),deterministic=True)[0]
        if t>=a:
            qs.append(state(e))
            us.append(cmd)
        e.step(cmd)
    qs.append(state(e))
    return np.array(qs),np.array(us)

def hash_array(q):
    return hashlib.sha256(q.tobytes()).hexdigest()

def tracks(seed,a,b):
    yield 'E',script()
    for v in (1,2,3):
        yield str(v),script(v,v)
        yield f'E{v}E',script(0,v,a,b)
        yield f'{v}E{v}',script(v,0,a,b)
    yield 'medley',np.repeat([0,1,2,0],64)

def trial(out):
    out=Path(out)
    out.mkdir()
    begin=time.monotonic()
    asymmetric()
    names={'A':'Atlas','J':'Jolt','B':'earth101'}
    p={letter:load(label) for letter,label in names.items()}
    ids={k:hashlib.sha256(Path('runs',name,'512.pt').read_bytes()).hexdigest() for k,name in names.items()}
    assert len(set(ids.values()))==3
    env,ref=Race(),Race()
    races=[];branches=[];details=[];snapshots={}
    times=('initial','end_change','post','finish')
    oracle={}
    for seed,a,b in starts():
        cuts=np.array([a+40,b,b+40,H])
        natural={}
        for k in p:
            for key,tape in tracks(seed,a,b):
                xs,gait=measure(env,p[k],seed,tape)
                natural[k,key]=xs
                metrics=dict(finish=xs[-1]) if key=='medley' else dict(zip(times,xs[cuts]))
                races.append(dict(seed=seed,camp=k,track=key,a=a if key!='medley' else 64,
                    b=b if key!='medley' else 192,x_a=xs[a if key!='medley' else 64],
                    **{t:metrics.get(t,'') for t in times},**gait))
        pair=[]
        for x in (1,2,3):
            both=[]
            for u,v in ((0,x),(x,0)):
                stay,changed=('E',f'E{x}E') if u==0 else (str(x),f'{x}E{x}')
                def delta(track):
                    return natural['J',track][cuts]-natural['A',track][cuts]
                # Uninterrupted oracle in explicit order, independent of the snapshot loop.
                for d,c in [('J','A'),('A','J'),('J','J'),('A','A')]:
                    for change in [True,False]:
                        qr,ur=handoff(ref,p[d],p[c],seed,u,v if change else u,a,b)
                        oracle[seed,u,v,d,c,change]=(qr,ur)
                f={}
                for d in 'AJ':
                    q=prefix(env,p[d],seed,u,a)
                    assert q[1]==env.data.qpos[0]
                    snapshots[f'{seed}_{u}_{d}']=q
                    for c in 'AJ':
                        y=[]
                        for change in (False,True):
                            tape=script(u,v if change else u,a,b)
                            qs,us=fork(env,q,p[c],a,tape)
                            qr,ur=oracle[seed,u,v,d,c,change]
                            qe,ue=require_close(qs,qr),require_close(us,ur)
                            dist=qs[cuts-a,1]-q[1]
                            if d==c:
                                full=natural[d,changed if change else stay]
                                require_close(dist,full[cuts]-full[a],1e-6)
                                require_close(full[:a+1],natural[d,stay][:a+1])
                            y.append(dist)
                            branches.append(dict(seed=seed,a=a,b=b,u=u,v=v,donor=d,controller=c,
                                change=int(change),donor_hash=ids[d],controller_hash=ids[c],snapshot=hash_array(q),
                                speed=q[10],pitch=q[3],x_a=q[1],**dict(zip(times,dist)),
                                recovery=dist[2]-dist[1],state_err=qe,action_err=ue,
                                trajectory=hash_array(qs),commands=hash_array(us)))
                            # Retain independently computed cut values, not the full arrays.
                            oracle[seed,u,v,d,c,change]=(qr[cuts-a,1]-qr[0,1],hash_array(qr[0]))
                        f[d+c]=y[1]-y[0]
                C,S,I,T=effects(f)
                require_close(C+S,T,1e-6)
                require_close(delta(changed)-delta(stay),T,1e-6)
                both.append((delta(changed),delta(stay),C,S,I))
                for i,t in enumerate((*times,'recovery')):
                    def cut(z):return z[i] if i<4 else z[2]-z[1]
                    details.append(dict(seed=seed,x=x,origin=u,cut=t,
                        **{k:cut(r) for k,r in f.items()},controller=cut(C),state=cut(S),
                        interaction=cut(I),T=cut(T),fixed=cut(delta(stay)),changing=cut(delta(changed))))
            P,E,ce,se,_=both[0]
            W,G,C,S,_=np.mean(both,0)
            require_close(P,E+ce+se,1e-6)
            require_close(W,G+C+S,1e-6)
        print(seed,len(branches),'branches checked',round(time.monotonic()-begin,2),flush=True)
    for e in (env,ref): e.close()
    dump(out/'races.csv',races)
    dump(out/'forks.csv',branches)
    dump(out/'effects.csv',details)
    np.savez_compressed(out/'snapshots.npz',**snapshots)
    # Independently rejoin raw exported records using identities, never CSV row order.
    import csv
    data=list(csv.DictReader((out/'forks.csv').open()))
    def validate(data):
        seen=set()
        for r in data:
            key=(*(int(r[k]) for k in ('seed','u','v')),r['donor'],r['controller'],bool(int(r['change'])))
            assert key not in seen
            seen.add(key)
            dist,snapshot=oracle[key]
            assert r['snapshot']==snapshot and ids[key[3]]==r['donor_hash'] and ids[key[4]]==r['controller_hash']
            require_close([float(r[k]) for k in times],dist,1e-6)
            require_close(float(r['recovery']),dist[2]-dist[1],1e-6)
        assert seen==set(oracle)
    validate(data[::-1])
    wrong=[r.copy() for r in data]
    for r in wrong:
        r['donor'],r['controller']=r['controller'],r['donor']
        r['donor_hash'],r['controller_hash']=r['controller_hash'],r['donor_hash']
    try: validate(wrong)
    except AssertionError: pass
    else: raise AssertionError('transposed trial accepted')
    assert len(branches)==480 and len(snapshots)==80
    summary=dict(seconds=time.monotonic()-begin,branches=len(branches),
        state_max=max(r['state_err'] for r in branches),action_max=max(r['action_err'] for r in branches),
        transposed_rejected=True)
    (out/'verified.json').write_text(json.dumps(summary))
    print(summary)

if __name__=='__main__':
    import sys
    trial(sys.argv[1])
