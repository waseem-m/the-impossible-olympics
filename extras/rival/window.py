"""Explain an attack using only already frozen outcomes. No score enters the actor."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rival import archive as ar, evaluate as ev, game as g, track as t, trajectory as tr, validation as val

HERE = ar.EVIDENCE/"window"
RULE = t.BASE/"MATCH.md"
PATHS = ("tournament","sample")
SUMMARIES = ("seeds","decisions","gaps","means")


def close(left,right):
    np.testing.assert_allclose(left,right,rtol=0,atol=1.e-10)


def cost(x,pmf):
    return np.sum(x*pmf,axis=1).mean()


def replace(x,active,policy,empty=0.):
    """Accumulate the next-decision effects from the last risk set to the first."""
    n,k = x.shape
    assert active.dtype==bool and active.shape==policy.shape==(n,k-1)
    assert np.isfinite(x).all() and empty in (0.,1.)
    pmf = tr.law(policy,active)
    risk = (1.-np.cumsum(pmf[:,:-1],axis=1)+pmf[:,:-1])*active
    # Form products directly. Subtracting from one can turn a nearly empty risk set into zero.
    exact = np.cumprod(np.column_stack([np.ones(n),1.-policy*active]),axis=1)[:,:-1]*active
    close(exact,risk)
    support = exact.sum(0)
    mass = pmf[:,:-1].sum(0)
    h = np.divide(mass,support,out=np.full_like(mass,float(empty)),where=support>0)
    close(np.clip(h,0.,1.),h)
    h = np.clip(h,0.,1.)
    clock = tr.law(np.broadcast_to(h,active.shape),active)
    continuation = x[:,-1].copy()
    parts = []
    for j in reversed(range(k-1)):
        change = continuation-x[:,j]
        gain = exact[:,j]*(policy[:,j]-h[j])*change
        parts.append(dict(index=j,eligible=support[j]/n,announcing=mass[j]/n,
                          clock=h[j],gain=gain.mean()))
        continuation -= h[j]*active[:,j]*change
    parts.reverse()
    learned,constant = cost(x,pmf),cost(x,clock)
    close(continuation.mean(),constant)
    close(sum(r["gain"] for r in parts),constant-learned)
    if active.all():
        close(clock.mean(0),pmf.mean(0))
    return pmf,parts,constant


@torch.no_grad()
def odds(bank,mode,model):
    x = torch.zeros((len(bank.keys),t.COUNT-1,g.WIDTH))
    x[:,:,:t.COUNT-1] = torch.eye(t.COUNT-1)
    if mode=="state":
        x[:,:,-7:] = torch.from_numpy(bank.sensors[:,:-1])
    logits = model.model(x)
    assert torch.isfinite(logits).all()
    return (logits[:,:,1]>logits[:,:,0]).double().numpy(), logits.double().softmax(-1)[:,:,1].numpy()


def score(bank,x,p,fixed):
    active = bank.active[:,:-1]
    pmf,parts,constant = replace(x,active,p)
    _,_,urgent = replace(x,active,p,empty=1.)
    d = cost(x,pmf)
    f = x[:,fixed].mean()
    reassigned = x.mean(axis=0)@pmf.mean(axis=0)
    info = dict(learned=d,returned=-d/20.,fixed=f,shuffled=reassigned,benefit=f-d,
                pairing=reassigned-d,timing_cost=reassigned-f,
                eligible_clock=constant,eligible_gain=constant-d,urgent_gain=urgent-d,
                empty=sum(v["eligible"]==0 for v in parts),
                warned=cost(bank.active,pmf),exposed=cost(bank.outcomes[:,:,9],pmf),
                waiting=pmf[:,-1].mean(),censored=np.mean(pmf[:,-1]*(~bank.active[:,-1])))
    close(info["pairing"]-info["timing_cost"],info["benefit"])
    return info,parts,pmf


def run(quick):
    _,choice = ar.inspect()
    models = ar.states()
    folders = (ar.ARCHIVE,"practice") if quick else (val.DEST,"challenge")
    if not quick:
        val.verify()
        official = ar.rows(val.DEST/"seeds.csv")
    table,decisions,gaps,averages = [],[],[],[]
    for name in t.RUNNERS:
        bank = ar.table(folders[0],name,folders[1])
        x = bank.outcomes[:,:,0]
        runner = t.entrant(name)["name"]
        for mode in g.MODES:
            seeds = g.SEEDS[:1] if quick else g.SEEDS
            for seed in seeds:
                rule = g.StopRule(models[g.label(mode,choice["mode"][mode],seed)])
                plan = g.assign(bank,mode,rule)
                tags = dict(runner=runner,mode=mode,seed=seed)
                trial = []
                for key,p in zip(PATHS,odds(bank,mode,rule),strict=True):
                    row,parts,prob = score(bank,x,p,choice["best"][name])
                    if mode=="clock":
                        close([row["eligible_gain"],row["urgent_gain"]],[0.,0.])
                    if key=="tournament":
                        np.testing.assert_array_equal(prob.argmax(axis=1),plan)
                        close(row["learned"],g.point(bank,plan)[:,0].mean())
                        close(row["shuffled"],ev.reassign(bank,plan)[:,0].mean())
                        if not quick:
                            one, = [v for v in official if (v["runner"],v["method"],int(v["seed"]))==
                                    (runner,mode,seed)]
                            for ours,theirs in (("learned","metres"),("shuffled","reassigned"),
                                                ("warned","announced"),("exposed","exposed")):
                                close(row[ours],float(one[theirs]))
                    trial.append(row)
                    table.append({**tags,"policy":key,**row})
                    for part in parts:
                        decisions.append({**tags,"policy":key,"announce":t.TIMES[part["index"]]/t.HZ,**part})
                gaps.append({**tags,**{k:trial[1][k]-trial[0][k] for k in
                                       ("learned","warned","exposed","returned","eligible_gain")}})
            for key in PATHS:
                subset = [z for z in table if (z["runner"],z["mode"],z["policy"])==(runner,mode,key)]
                assert [v["seed"] for v in subset]==list(seeds)
                means = {k:np.mean([v[k] for v in subset]) for k in row}
                averages.append(dict(runner=runner,mode=mode,policy=key,n=len(seeds),**means))
    return table,decisions,gaps,averages


def check(dest,write,quick):
    results = run(quick)
    def store(path):
        for key,rows in zip(SUMMARIES,results,strict=True):
            ev.export(path/f"{key}.csv",rows)
        digests = {k:t.sha(path/f"{k}.csv") for k in SUMMARIES}
        index = val.DEST if not quick else ar.ARCHIVE
        record = dict(source=t.sha(Path(__file__)),law=t.sha(Path(tr.__file__)),rules=t.sha(RULE),
                      practice=t.sha(ar.ARCHIVE/"receipt.json"),block=t.sha(index/"receipt.json"),
                      quick=quick,files=digests)
        (path/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    if write:
        assert not quick or dest.resolve()!=HERE.resolve()
        dest.mkdir(parents=True,exist_ok=False)
        store(dest)
    else:
        with TemporaryDirectory() as folder:
            out = Path(folder)
            store(out)
            assert ar.index(out)==ar.index(dest)
            assert ar.read(out/"receipt.json")==ar.read(dest/"receipt.json")
    print("Runner, observations, policy, matching benefit, eligible gain, clock cost, metres")
    for row in results[-1]:
        print(row["runner"],row["mode"],row["policy"],
              *[round(row[k],5) for k in ("pairing","eligible_gain","timing_cost","learned")])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--dest",type=Path,default=HERE)
    opts = p.parse_args()
    check(opts.dest,opts.write,opts.quick)
