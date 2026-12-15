"""Locked race bank and within-state controller exchanges. No learning."""
import argparse
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import mujoco as mj

from arena import Race, H, script
from batch import location, instantiate, records, dump, read, write_json, jobs, verify_trials
from evaluate import effects, require_close, asymmetric
from forks import prefix, fork, state, handoff, hash_array
from protocol import SEEDS, CAMPS, DATA, check, starts, courses, digest
from train import action

TIMES=("initial","end_change","post","finish")
CUTS=(*TIMES,"recovery")


def intervals(x):
    return dict(zip(CUTS,(*x,x[2]-x[1])))


def race(e,policy,start,tape):
    o,_=e.reset(seed=start,options=dict(tape=tape))
    x0=e.x0
    Q=[state(e)]
    U=[]
    value=0.
    count=[0,0]
    last=[False,False]
    inv=air=drag=0
    foot=[e.model.geom(name).id for name in ("bfoot","ffoot")]
    body=[e.model.geom(name).id for name in ("head","torso")]
    for t in range(H):
        assert e.t==t and e.w==tape[t]
        u=action(policy,o)
        o,r,done,trunc,_=e.step(u)
        assert done==(t==H-1) and not trunc
        value+=r
        U.append(u)
        Q.append(state(e))
        # Contact occurrence during the final integrator substep of each decision.
        touching=e.data.contact.geom
        now=[g in touching for g in foot]
        for j in (0,1):
            count[j]+=int(now[j] and not last[j])
        last=now
        air+=int(not any(now))
        drag+=int(any(g in touching for g in body))
        inv+=int(np.cos(e.data.qpos[2])<0.)
    Q,U=np.array(Q),np.array(U)
    dx=Q[:,1]-x0
    require_close(dx[-1],value)
    assert np.isfinite(Q).all() and np.isfinite(U).all() and np.array_equal(tape,e.last[0])
    return dx,dict(x0=x0,return_m=value,trajectory=hash_array(Q),commands=hash_array(U),
                   rear=count[0],front=count[1],air_s=air*.05,drag_s=drag*.05,
                   inverted_s=inv*.05,bounded=np.mean(abs(U)>=1.))


def donor_data(e,q):
    assert q[1]==e.data.qpos[0] and q[10]==e.data.qvel[0]
    mj.mj_forward(e.model,e.data)
    ground=e.data.contact.geom
    return dict(x_a=q[1],speed=q[10],pitch=q[3],rear=int(e.model.geom("bfoot").id in ground),
                front=int(e.model.geom("ffoot").id in ground),ground=int(len(ground)>0))


def validate(rows,oracle,ids):
    """Independent re-join after serialization. Off-diagonal labels must be correct."""
    found=set()
    for r in rows:
        key=(*(int(r[k]) for k in ("start","u","v")),r["donor"],r["controller"],int(r["change"]))
        assert key not in found
        found.add(key)
        dist,snapshot,qhash,uhash=oracle[key]
        assert r["snapshot"]==snapshot and ids[key[3]]==r["donor_hash"] and ids[key[4]]==r["controller_hash"]
        assert r["trajectory"]==qhash and r["commands"]==uhash
        require_close([float(r[k]) for k in CUTS],list(intervals(dist).values()))
    assert found==set(oracle)


def cross(seed,p,ids,bank,folder,*,pair_only=False):
    """Full original study by default. The motor replication excludes the Cup."""
    tags="AJ" if pair_only else "BAJ"
    assert set(p)==set(ids)==set(tags)
    n_races=20 if pair_only else 48
    begin=time.monotonic()
    folder.mkdir(parents=True)
    asymmetric()
    e,ref=Race(),Race()
    races,branches,details,snaps,oracle=[],[],[],{},{}
    for start,a,b in bank:
        cuts=np.array([a+40,b,b+40,H])
        natural={}
        for name,tape in courses(a,b,medleys=not pair_only):
            medley=len(name)==4
            t0,t1=(64,192) if medley else (a,b)
            ix=[t0+40,t1,t1+40,H]
            for k in tags:
                dx,info=race(e,p[k],start,tape)
                natural[k,name]=dx
                races.append(dict(seed=seed,start=start,camp=k,track=name,a=t0,b=t1,
                                  x_a=dx[t0],**intervals(dx[ix]),**info,weights=ids[k]))
        for x in (1,2,3):
            for u,v in ((0,x),(x,0)):
                stay,change=str(u)*3,f"{u}{v}{u}"
                # Reference trajectories always run from a fresh reset with a handoff.
                for d,c in [("J","A"),("A","J"),("J","J"),("A","A")]:
                    for changed in (1,0):
                        qr,ur=handoff(ref,p[d],p[c],start,u,v if changed else u,a,b)
                        oracle[start,u,v,d,c,changed]=(qr[cuts-a,1]-qr[0,1],hash_array(qr[0]),
                                                        hash_array(qr),hash_array(ur))
                f={}
                for d in "AJ":
                    q=prefix(e,p[d],start,u,a)
                    posture=donor_data(e,q)
                    tag=f"{start}_{u}_{d}"
                    if tag in snaps:
                        require_close(q,snaps[tag],0.)
                    snaps[tag]=q
                    for c in "AJ":
                        y=[]
                        for changed in (0,1):
                            tape=script(u,v if changed else u,a,b)
                            qs,us=fork(e,q,p[c],a,tape)
                            dist=qs[cuts-a,1]-q[1]
                            refdist,snap,qh,uh=oracle[start,u,v,d,c,changed]
                            # Equal hashes require bitwise equality across whole arrays.
                            assert qh==hash_array(qs) and uh==hash_array(us) and snap==hash_array(q)
                            require_close(dist,refdist,0.)
                            if d==c:
                                full=natural[d,change if changed else stay]
                                require_close(dist,full[cuts]-full[a])
                                require_close(full[:a+1],natural[d,stay][:a+1])
                            y.append(dist)
                            branches.append(dict(seed=seed,start=start,x=x,a=a,b=b,u=u,v=v,donor=d,
                                controller=c,change=changed,donor_hash=ids[d],controller_hash=ids[c],
                                snapshot=snap,**posture,**intervals(dist),trajectory=qh,commands=uh))
                        f[d+c]=y[1]-y[0]
                C,S,I,T=effects(f)
                fixed=(natural["J",stay]-natural["A",stay])[cuts]
                changed=(natural["J",change]-natural["A",change])[cuts]
                require_close(C+S,T)
                require_close(changed-fixed,T)
                outputs=dict(**f,C=C,S=S,I=I,T=T,fixed=fixed,changing=changed,
                             on_A=f["AJ"]-f["AA"],on_J=f["JJ"]-f["JA"])
                for when in CUTS:
                    details.append(dict(seed=seed,start=start,x=x,origin=u,cut=when,
                        **{k:intervals(r)[when] for k,r in outputs.items()}))
    e.close()
    ref.close()
    assert len(snaps)==8*len(bank) and len(branches)==48*len(bank) and len(races)==n_races*len(bank)
    dump(folder/"races.csv",races)
    dump(folder/"forks.csv",branches)
    dump(folder/"effects.csv",details)
    np.savez_compressed(folder/"snapshots.npz",**snaps)
    rows=records(folder/"forks.csv")
    validate(rows[::-1],oracle,ids)
    for row in rows:
        row["controller"],row["donor"]=row["donor"],row["controller"]
        row["controller_hash"],row["donor_hash"]=row["donor_hash"],row["controller_hash"]
    try:
        validate(rows,oracle,ids)
    except AssertionError:
        pass
    else:
        raise AssertionError("incorrect swap accepted")
    summary=dict(seed=seed,seconds=time.monotonic()-begin,starts=len(bank),snapshots=len(snaps),
                 branches=len(branches),races=len(races),transposed_rejected=True,
                 bitwise_handoffs=True,hashes={f.name:digest(f) for f in sorted(folder.iterdir())})
    write_json(folder/"verified.json",summary)
    print("verified",seed,len(branches),"branches",round(summary["seconds"],2),"s",flush=True)


def production(seed):
    folder=DATA/"analysis"/str(seed)
    if (folder/"verified.json").exists():
        for name,h in read(folder/"verified.json")["hashes"].items():
            assert digest(folder/name)==h
        return
    paths={c[0]:location("study",seed,c) for c in CAMPS}
    p={k:instantiate(path,1024) for k,path in paths.items()}
    ids={k:digest(path/"1024.pt") for k,path in paths.items()}
    assert len(set(ids.values()))==3
    cross(seed,p,ids,starts("study"),folder)


def main(workers):
    check()
    tasks=list(jobs("study"))
    verify_trials("study",tasks)
    for job in tasks:
        assert read(job["path"]/"done.json")["rounds"]==1024
    with get_context("fork").Pool(workers) as pool:
        pool.map(production,SEEDS["study"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=8)
    main(parser.parse_args().j)
