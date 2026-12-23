"""Reproduce the original training paths and observe the missing practice curves."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch
from torch.nn.functional import linear

from rival import archive as ar, game as g, evaluate as ev, track as t

DEST = ar.EVIDENCE/"exploration"
LOG = ("approx_kl","clip_fraction","entropy_loss","value_loss","policy_gradient_loss")
EVERY = 5


class Observer(g.Timing):
    """Only count entries already revealed by the terminal reward."""
    def __init__(self,bank,mode,counts):
        super().__init__(bank,mode)
        self.counts = counts

    def step(self,action):
        result = super().step(action)
        if result[2]:
            j = result[4]["time_index"]
            self.counts[self.i,j] += 1
        return result


@lru_cache(None)
def documents():
    states = ar.states()
    sources = ar.read(ar.ARCHIVE/"receipt.json")
    with gzip.open(ar.ARCHIVE/"curves.csv.gz","rt") as f:
        expected = {(v["fit"],int(v["update"])):v for v in csv.DictReader(f)}
    school,practice = [ar.table(ar.ARCHIVE,"leg",part) for part in ("school","practice")]
    return states,sources,expected,school,practice


def equal(weights,reference):
    assert list(weights)==list(reference)
    for key,old in reference.items():
        new = weights[key].detach()
        assert new.dtype==old.dtype and new.shape==old.shape
        assert new.numpy().tobytes()==old.numpy().tobytes()


def law(hazard,alive):
    """Probability of a binding announcement. Censored waits are assigned to the deadline."""
    assert hazard.shape==alive.shape and not np.any(alive[:,1:]&~alive[:,:-1])
    assert np.all((hazard>=0)&(hazard<=1))
    p = hazard*alive
    risk = np.cumprod(np.column_stack([np.ones(len(p)),1-p]),axis=1)
    z = np.column_stack([p*risk[:,:-1],risk[:,-1]])
    np.testing.assert_allclose(z.sum(axis=1),1.,atol=1e-14,rtol=0)
    return z


@torch.no_grad()
def measure(bank,mode,weights):
    assert mode in g.MODES
    x = torch.zeros((len(bank.keys),t.COUNT-1,g.WIDTH))
    x[:,:,:t.COUNT-1] = torch.eye(t.COUNT-1)
    if mode=="state":
        x[:,:,-7:] = torch.from_numpy(bank.sensors[:,:-1])
    for part in ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net"):
        x = linear(x,weights[part+".weight"],weights[part+".bias"])
        if part!="action_net":
            x = x.tanh()
    hazard = x.double().softmax(-1).numpy()[:,:,1]
    alive = bank.active[:,:-1]
    dist = law(hazard,alive)
    announce = np.column_stack([(x.argmax(-1).numpy()==1)&alive,np.ones(len(x),bool)]).argmax(-1)
    entropy = -(dist*np.log(np.maximum(dist,1.e-300))).sum(axis=-1)
    distances = bank.outcomes[:,:,0]
    return dict(deterministic=g.point(bank,announce)[:,0].mean(),
                stochastic=(dist*distances).sum(-1).mean(),entropy=entropy.mean(),
                deadline=dist[:,-1].mean(),times=len(np.unique(announce)))


def repeat(job):
    mode,rate,seed = job
    tag = g.label(*job)
    started,cpu = monotonic(),process_time()
    states,receipt,expected,school,practice = documents()
    visits = np.zeros((len(school.keys),t.COUNT),np.int32)
    lanes = g.DummyVecEnv([lambda:Observer(school,mode,visits) for _ in range(g.BATCH)])
    config = dict(receipt["schema"]["config"],seed=seed,learning_rate=rate)
    net = dict(net_arch=dict(pi=[32,32],vf=[32,32]),activation_fn=torch.nn.Tanh,
               optimizer_kwargs={"eps":1.e-5})
    checkpoints,verified = [],[]
    def sample(i,weights):
        checkpoints.append(dict(mode=mode,rate=rate,seed=seed,update=i,decisions=i*g.STEPS*g.BATCH,
                                outcomes=visits.sum(),distinct=np.count_nonzero(visits),
                                **measure(practice,mode,weights)))

    class Reproduction(g.sb.PPO):
        def train(self):
            super().train()
            k = self.num_timesteps//(g.STEPS*g.BATCH)
            original = expected[tag,k]
            assert int(original["races"])==visits.sum() and int(original["decisions"])==self.num_timesteps
            counts = visits.sum(axis=0)
            for j,value in zip(t.TIMES,counts,strict=True):
                assert value==int(original[str(j)])
            for field in LOG:
                assert str(self.logger.name_to_value["train/"+field])==original[field],(k,field)
            verified.append(k)
            if k%EVERY==0:
                sample(k,self.policy.state_dict())

    model = Reproduction("MlpPolicy",lanes,policy_kwargs=net,**config)
    with torch.no_grad():
        model.policy.action_net.bias[1] = -2.75
    equal(model.policy.state_dict(),states[f"start-{seed}"])
    sample(0,model.policy.state_dict())
    model.learn(g.STEPS*g.BATCH*g.UPDATES)
    lanes.close()
    assert verified==list(range(1,g.UPDATES+1))
    equal(model.policy.state_dict(),states[tag])
    return checkpoints,visits,dict(fit=tag,seconds=monotonic()-started,cpu=process_time()-cpu,
        matched=len(verified),terminal=int(visits.sum()),distinct=int(np.count_nonzero(visits)))


def versions():
    return dict(program=t.sha(Path(__file__)),protocol=t.sha(t.BASE/"AUDIT.md"),
                archive=t.sha(ar.ARCHIVE/"receipt.json"),original=ar.sources())


def replay(dest,workers,small):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    jobs = ar.TRIALS[:1] if small else ar.TRIALS
    summaries,rows,cells = [],[],[]
    with get_context("fork").Pool(workers) as pool:
        for i,(curve,table,check) in enumerate(pool.imap(repeat,jobs),1):
            summaries.append(check)
            rows.extend(curve)
            cells.append(table)
            print(i,len(jobs),check["fit"],check["distinct"],round(check["cpu"],2),flush=True)
    ev.export(dest/"curves.csv",rows)
    ev.export(dest/"overhead.csv",summaries)
    with (dest/"visits.npz").open("xb") as f:
        np.savez_compressed(f,cells=np.stack(cells))
    record = dict(sources=versions(),workers=workers,small=small,seconds=monotonic()-start,
                  cpu=sum(v["cpu"] for v in summaries),files=ar.index(dest))
    (dest/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


def check(dest=DEST,small=False):
    info = ar.read(dest/"receipt.json")
    assert info["sources"]==versions() and info["small"]==small and info["files"]==ar.index(dest)
    jobs = ar.TRIALS[:1] if small else ar.TRIALS
    states,receipt,expected,school,practice = documents()
    fits = ar.rows(dest/"overhead.csv")
    rows = ar.rows(dest/"curves.csv")
    with np.load(dest/"visits.npz",allow_pickle=False) as z:
        counts = z["cells"]
    assert counts.shape==(len(jobs),len(school.keys),t.COUNT)
    assert (counts>=0).all() and counts.dtype==np.int32
    assert len(rows)==len(jobs)*(g.UPDATES//EVERY+1)
    original = {g.label(v["mode"],float(v["rate"]),int(v["seed"])):v for v in ar.rows(ar.EVIDENCE/"training.csv")}
    for job,check,visit in zip(jobs,fits,counts,strict=True):
        mode,rate,seed = job
        tag = g.label(*job)
        assert check["fit"]==tag and int(check["matched"])==g.UPDATES
        obs = [r for r in rows if g.label(r["mode"],float(r["rate"]),int(r["seed"]))==tag]
        assert int(check["terminal"])==int(original[tag]["races"])==visit.sum()
        assert int(check["distinct"])==int(obs[-1]["distinct"])==np.count_nonzero(visit)
        a = expected[tag,g.UPDATES]
        np.testing.assert_array_equal([int(a[str(j)]) for j in t.TIMES],visit.sum(axis=0))
        for r,w in zip((obs[0],obs[-1]),ar.state_keys(*job),strict=True):
            for k,v in measure(practice,mode,states[w]).items():
                np.testing.assert_allclose(v,float(r[k]),rtol=0,atol=1e-11)
        assert float(obs[-1]["deterministic"])==float(original[tag]["practice"])
        prior = 0
        for u,v in zip(range(0,g.UPDATES+1,EVERY),obs,strict=True):
            assert u==int(v["update"]) and int(v["decisions"])==u*g.STEPS*g.BATCH
            assert prior<=int(v["distinct"])<=int(v["outcomes"])
            prior = int(v["distinct"])
            if u:
                assert int(v["outcomes"])==int(expected[tag,u]["races"])
            assert 0<=float(v["entropy"])<=np.log(t.COUNT)+1e-10
            assert np.isfinite([float(v[k]) for k in ("deterministic","stochastic")]).all()
    print(len(fits),"training paths checked,",len(rows),"curve points and",counts.sum(),"terminal outcomes")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--small",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    if a.run:
        replay(a.run,a.workers,a.small)
    check(a.run or DEST,a.small)
