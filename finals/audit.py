"""Independent scientific checks from small saved samples, full manifests and complete trajectories."""
from pathlib import Path
import argparse
import numpy as np
import torch as th
from arena import H,Race,rng
from batch import read,records,location,jobs
from learning import build,weights
from protocol import CAMPS,LOCK,SEEDS,METHODS,ROOT,DATA,digest,check,starts
from evaluate import require_close
from results import table,train_report


def signals(b):
    r,v=b["r"].astype(float),b["v"].astype(float)
    delta=r+np.r_[v[1:],0.]-v
    gae=np.empty_like(delta)
    acc=0.
    for i in range(H-1,-1,-1):
        acc=delta[i]+.95*acc
        gae[i]=acc
    err=require_close(gae,b["adv"],1e-5)
    return delta,gae,err


def restore_sample(b,net):
    x=th.from_numpy(b["obs"])
    z=th.from_numpy(b["z"])
    assert (abs(z)>1).any()
    with th.no_grad():
        v,lp,_=net.evaluate_actions(x,z)
        require_close(v.flatten().numpy(),b["v"],1e-6)
        mean=net.get_distribution(x).distribution.mean
        log=net.log_std.double()
        manual=-.5*(((z.double()-mean.double())/log.exp())**2+2*log+np.log(2*np.pi)).sum(1)
        return require_close(manual.numpy(),b["lp"],1e-5)


def replay(b,e):
    obs,_=e.reset()
    for i,z in enumerate(b["z"]):
        require_close(obs,b["obs"][i],0.)
        assert e.w==b["w"][i]
        obs,r,done,trunc,_=e.step(z.clip(-1,1))
        require_close(r,b["r"][i],1e-6)
        assert not trunc and done==(i==H-1)
    return float(e.last[2])


def example():
    base=ROOT/"design"/"pilot"
    m=build("Jolt",101,"PPO",.0003,.2)
    a,j=[np.load(base/f"{label}-episode.npz") for label in ("atlas","jolt")]
    for k in ("obs","v","z","r","lp"):
        np.testing.assert_array_equal(a[k][:38],j[k][:38])
    assert (j["w"][:38]==1).all() and j["w"][38]==0 and (a["w"]==1).all()
    data=[]
    t=22
    for b,camp in [(a,"Atlas"),(j,"Jolt")]:
        agent=build(camp,101,"PPO",.0003,.2)
        replay(b,agent.env.envs[0])
        restore_sample(b,agent.policy)
        agent.env.close()
        d,g,_=signals(b)
        data.append(dict(name=camp,tick=t,dx=float(b["r"][t]),value=float(b["v"][t]),
                         next_value=float(b["v"][t+1]),delta=d[t],gae_next=g[t+1],gae=g[t]))
    rows=[]
    for i in (0,1):
        m.policy.load_state_dict(th.load(base/f"{i}.pt",weights_only=True,map_location="cpu"))
        with th.no_grad():
            _,lp,_=m.policy.evaluate_actions(th.from_numpy(j["obs"]),th.from_numpy(j["z"]))
        rows.append(float(lp[t]))
    m.env.close()
    require_close(rows[0],j["lp"][t],1e-5)
    ratio=np.exp(rows[1]-rows[0])
    assert data[0]["gae"]<0<data[1]["gae"] and ratio>1.2
    table("one_decision",data)
    table("policy_ratio",[dict(agent="Jolt",before=rows[0],after=rows[1],ratio=ratio,
               effective=min(ratio,1.2),**{f"z{i}":float(v) for i,v in enumerate(j["z"][t])})])
    print(data,"ratio",ratio)


def full():
    check()
    out=[]
    for phase in ("grid","advance","study","screen","compare"):
        train_report(phase)
        tasks=list(jobs(phase))
        if phase=="advance":
            continue
        for task in tasks:
            folder=task["path"]
            config=read(folder/"config.json")
            b=np.load(folder/"sample.npz")
            m=build(*[config[k] for k in ("camp","seed","method","rate","width")])
            assert weights(m.policy)==config["init"]
            for k,v in th.load(folder/"0.pt",weights_only=True).items():
                assert th.equal(m.policy.state_dict()[k],v)
            _,_,gae_err=signals(b)
            lp_err=restore_sample(b,m.policy)
            metres=replay(b,m.env.envs[0])
            state=th.load(folder/f"{task['until']}.pt",weights_only=True)
            m.policy.load_state_dict(state)
            assert weights(m.policy)==read(folder/"done.json")["final"]
            m.env.close()
            out.append(dict(path=str(folder.relative_to(DATA)),first_return=metres,
                            lp_error=lp_err,gae_buffer_error=gae_err,ppo=config["used_gae"]))
    table("retrace",out)
    print("First lane samples checked",len(out),"max errors",max(r["lp_error"] for r in out),
          max(r["gae_buffer_error"] for r in out))
    for seed in SEEDS["compare"]:
        batches=[np.load(location("compare",seed,"Jolt",m)/"sample.npz") for m in METHODS]
        for b in batches[1:]:
            for k in b.files:
                np.testing.assert_array_equal(b[k],batches[0][k])
    test={start for key in ("grid","screen","compare","study","show") for start,_,_ in starts(key)}
    for phase,rounds in (("grid",512),("study",1024),("screen",256),("compare",512)):
        for seed in SEEDS[phase]:
            assert all(int(rng(seed,i,10+lane).integers(2**32)) not in test
                       for i in range(rounds) for lane in range(6))
    print("All allocated starts absent from task training resets.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    example()
    if args.full:
        full()
