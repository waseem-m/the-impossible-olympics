"""CPU reproduction of deterministic decisions and exact stochastic values from the CUDA pilot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from choices import core as c, pilot


def independently(weights,inputs,active,distances):
    """Explicit single-policy loop with absorbing actions. Does not use the batched hazard code."""
    x = inputs
    for j in (0,2,4):
        x = torch.nn.functional.linear(x,weights[j],weights[j+1])
        if j<4:
            x = x.tanh()
    a = x.reshape(len(active),20,2).double()
    p = a.softmax(-1)[:,:,1].numpy()
    survival = np.ones(len(a))
    v = np.zeros_like(survival)
    chosen = np.full(len(a),20)
    for t in range(20):
        now = np.where(active[:,t],p[:,t],0.)
        v += (now*survival)*distances[:,t]
        survival *= 1-now
        stop = active[:,t] & (p[:,t]>.5) & (chosen==20)
        chosen[stop] = t
    return chosen,v+survival*distances[:,20]


def validate(src,base):
    r = json.loads((base/"receipt.json").read_text())
    for k,path in (("school",src/"leg-school.npz"),("validation",src/"leg-practice.npz"),
                   ("core",Path(c.__file__)),("program",Path(pilot.__file__)),
                   ("csv",base/"results.csv"),("arrays",base/"results.npz")):
        assert c.sha(path)==r[k],k
    train = c.read(src/"leg-school.npz",c.SCHOOL,256)
    v = c.read(src/"leg-practice.npz",c.PRACTICE,96)
    assert r["active"]==int(train.active.sum()) and r["practice"]==len(v.keys)
    with (base/"results.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(base/"results.npz",allow_pickle=False) as z:
        assert len(rows)==len(pilot.RECIPES)==len(z["picks"])==r["policies"]
        assert z["curve"].shape==(256,3,len(rows)) and np.isfinite(z["curve"]).all()
        w = [torch.from_numpy(z[f"p{i}"]) for i in range(6)]
        predictions = z["picks"]
        for i,(row,recipe) in enumerate(zip(rows,pilot.RECIPES)):
            assert (int(row["seed"]),row["mode"],row["method"],float(row["temperature"]))==recipe
            inputs = v.tensors([recipe[1]],"cpu")[0][0]
            times,expected = independently([t[i] for t in w],inputs,v.active,v.costs)
            np.testing.assert_array_equal(times,predictions[i])
            # Average over every reassignment independently of the timing histogram code.
            direct = v.costs[np.arange(len(times)),times]
            for key,value in (("expected",expected.mean()),("deterministic",direct.mean()),
                              ("assigned_randomly",v.costs[:,times].mean())):
                np.testing.assert_allclose(value,float(row[key]),rtol=0,atol=2e-5)
            assert int(row["times"])==len(set(times))
    print("Replayed",predictions.size,"deterministic assignments on CPU and matched stochastic values.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("records",type=Path,nargs="?",default=Path("choices/evidence/pilot"))
    a = p.parse_args()
    validate(a.source,a.records)
