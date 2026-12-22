"""Study the record a PPO timing rival already earned. No field or film accesses."""
import argparse
import json
from itertools import product
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch
import torch.nn.functional as F

from choices import second as s, core as c, refine
from rival import archive as ar


ROOT = s.HERE/"evidence/budget"
BOOKS = ("notebook", "continued", "random", "neighbour")
ENTRIES = list(product(s.SIGNALS, BOOKS, refine.SEEDS))
ORIGINAL = ar.EVIDENCE/"exploration"
CONTINUATION = s.HERE/"evidence/training/visits.npz"
COSTS = s.SOURCE/"costs.csv"
STEPS = 256


def sources():
    paths = (Path(__file__), s.HERE/"FEEDBACK_BUDGET.md", ORIGINAL/"overhead.csv",
             ORIGINAL/"visits.npz", CONTINUATION, COSTS, ar.ARCHIVE/"leg-school.npz")
    return dict(engine=s.stamp(), additional={str(i):c.sha(p) for i,p in enumerate(paths)})


def record(seed, old, more):
    """Allocation takes counts only. Tie randomization is over the entire grid."""
    assert old.shape == more.shape and min(old.min(), more.min()) >= 0
    observed = old > 0
    continued = observed | (more > 0)
    extra = int(continued.sum() - observed.sum())
    choices = np.flatnonzero(~observed)
    uniform = observed.copy()
    uniform.flat[np.random.default_rng(302000 + seed).choice(choices, extra, replace=False)] = True
    center = np.where(observed.any(1), old.argmax(1), old.shape[1]-1)
    gaps = np.abs(np.arange(old.shape[1]) - center[:, None])
    jitter = np.random.default_rng(303000 + seed).uniform(size=old.shape)
    order = np.lexsort((jitter.flat[choices], gaps.flat[choices]))
    near = observed.copy()
    near.flat[choices[order[:extra]]] = True
    assert uniform.sum() == near.sum() == continued.sum()
    return dict(zip(BOOKS, (observed, continued, uniform, near)))


def coverage():
    overhead = refine.read_rows(ORIGINAL/"overhead.csv")
    rows = refine.read_rows(COSTS)
    data = {}
    counts = {}
    with np.load(ORIGINAL/"visits.npz", allow_pickle=False) as old, np.load(
            CONTINUATION, allow_pickle=False) as more:
        start = old["cells"]
        assert start.shape == (len(overhead), len(c.SCHOOL), c.N+1)
        for seed in refine.SEEDS:
            i, = [i for i,r in enumerate(overhead) if r["fit"] == f"state-10-{seed}"]
            row, = [r for r in rows if int(r["seed"]) == seed and r["method"] == "extra320"]
            visits = more[f"{seed}/320"]
            assert np.count_nonzero(start[i]) == int(overhead[i]["distinct"])
            assert start[i].sum() == int(overhead[i]["terminal"])
            assert visits.sum() == int(row["queries"])
            assert np.count_nonzero(visits) == int(row["distinct"])
            data[seed] = record(seed, start[i], visits)
            counts[seed] = (int(start[i].sum()), int(visits.sum()))
    return np.stack([data[seed][menu] for _,menu,seed in ENTRIES]), counts


def restrict(training, mask, device):
    """The last known score is a terminal value even when the deadline wasn't seen."""
    known = torch.as_tensor(mask, dtype=torch.bool, device=device)
    x,alive,d = training.tensors(["state"] * len(mask), device)
    indices = torch.arange(c.N+1, device=device)
    last = torch.where(known, indices, -1).amax(-1)
    allowed = known[:, :, :-1] & (indices[:-1] < last[:, :, None]) & alive
    end = d.expand(len(mask), -1, -1).gather(-1, last.clamp_min(0)[:, :, None])
    end = torch.where(last[:, :, None] >= 0, end, 0.)
    dist = torch.cat((torch.where(allowed, d[:, :-1], 0.), end), -1)
    obs = torch.where(allowed.flatten(1,2)[:, :, None], x, 0.)
    return obs, allowed, dist


@torch.no_grad()
def advice(logit, allowed, dist):
    prob = logit.sigmoid() * allowed
    value = dist[:, :, -1]
    later = []
    for t in reversed(range(c.N)):
        later.append(value)
        value = torch.lerp(value, dist[:, :, t], prob[:, :, t])
    shift = torch.stack(later[::-1], -1) - dist[:, :, :-1]
    target = (logit + shift / 8.).sigmoid()
    reach = s.waiting(logit, allowed)
    return target, reach / reach.sum((1,2), keepdim=True).clamp_min(1.)


def fit(start, table, mask, exact, device, steps=STEPS):
    x,a,d = restrict(table, mask, device)
    exact = torch.as_tensor(exact, device=device)
    assert exact.shape == (len(mask),)
    w = [v.to(device).detach().clone().requires_grad_(True) for v in start]
    optim = torch.optim.Adam(w, lr=.003, eps=1e-5)
    trace = []
    for j in range(steps):
        l = c.logits(w, x)
        if j % 8 == 0:
            teacher, weights = advice(l, a, d)
        imitation = (F.binary_cross_entropy_with_logits(l, teacher, reduction="none") * weights).sum((1,2))
        expected = (c.law(l, a)*d).sum(-1).mean(-1)
        loss = torch.where(exact, expected/20., imitation)
        optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        norm = c.clip(w)
        trace.append(torch.stack((loss.detach(), expected.detach(), norm)))
        optim.step()
    return [p.detach().cpu() for p in w], torch.stack(trace).cpu().numpy(), a.cpu().numpy()


def study():
    table = c.read(ar.ARCHIVE/"leg-school.npz", c.SCHOOL)
    _,_,parents,_ = s.data()
    mask, counts = coverage()
    start = s.inherited(ENTRIES, parents)
    return table, start, mask, counts


def ledger(mask, counts, allowed):
    known = {seed:int(mask[j].sum()) for j,(k,m,seed) in enumerate(ENTRIES)
             if k == "reached" and m == "notebook"}
    for j,(k,m,seed) in enumerate(ENTRIES):
        before, on_top = counts[seed]
        added = int(mask[j].sum()) - known[seed]
        queries = 0 if m == "notebook" else on_top if m == "continued" else added
        yield dict(method=k, allocation=m, seed=seed, original_scores=before, original_distinct=known[seed],
                   extra_scores=queries, extra_unique=added, pairs=int(mask[j].sum()),
                   comparable=int(allowed[j].any(-1).sum()), readings=int(allowed[j].sum()),
                   useful_presentations=int(allowed[j].sum())*STEPS,
                   padded_presentations=len(c.SCHOOL)*c.N*STEPS, updates=STEPS)


def train(folder, device):
    folder.mkdir(exist_ok=False, parents=True)
    begun = monotonic(), process_time()
    hardware = c.hardware(device)
    table,start,mask,counts = study()
    exact = [k == "exact" for k,_,_ in ENTRIES]
    began = monotonic()
    weights,trace,allowed = fit(start, table, mask, exact, device)
    seconds = monotonic()-began
    assert np.isfinite(trace).all() and all(torch.isfinite(w).all() for w in weights)
    with (folder/"students.npz").open("xb") as f:
        np.savez_compressed(f, mask=mask, trace=trace, **{f"p{i}":p.numpy() for i,p in enumerate(weights)})
    refine.write(folder/"ledger.csv", list(ledger(mask, counts, allowed)))
    info = dict(inputs=sources(), fits=ENTRIES, steps=STEPS, device=device, hardware=hardware,
                torch=torch.__version__, numpy=np.__version__, fit_seconds=seconds,
                wall_seconds=monotonic()-begun[0], cpu_seconds=process_time()-begun[1],
                peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                students=c.sha(folder/"students.npz"), ledger=c.sha(folder/"ledger.csv"))
    with (folder/"receipt.json").open("x") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(len(ENTRIES), hardware, seconds, info["peak_bytes"], flush=True)


def validate(folder=ROOT/"fits", rebuild=False):
    info = json.loads((folder/"receipt.json").read_text())
    assert info["fits"] == [list(t) for t in ENTRIES] and info["steps"] == STEPS
    assert info["inputs"] == sources() and info["ledger"] == c.sha(folder/"ledger.csv")
    assert info["students"] == c.sha(folder/"students.npz")
    table, start, mask, counts = study()
    with np.load(folder/"students.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["mask"], mask)
        params = [torch.from_numpy(z[f"p{i}"]) for i in range(6)]
        assert all(p.shape == q.shape and torch.isfinite(p).all() for p,q in zip(params,start,strict=True))
        assert z["trace"].shape == (STEPS, 3, len(ENTRIES)) and np.isfinite(z["trace"]).all()
        if rebuild:
            device = info["device"]
            c.hardware(device)
            exact = [k == "exact" for k,_,_ in ENTRIES]
            weights, trace, _ = fit(start, table, mask, exact, device)
            np.testing.assert_array_equal(trace, z["trace"])
            for p,q in zip(params,weights,strict=True):
                assert torch.equal(p, q)
    allowed = restrict(table, mask, "cpu")[1].numpy()
    rows = list(ledger(mask, counts, allowed))
    assert [{k:str(v) for k,v in r.items()} for r in rows] == refine.read_rows(folder/"ledger.csv")
    return params


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--check", type=Path)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    if args.train:
        train(args.train, args.device)
    else:
        print("Verified", len(validate(args.check or ROOT/"fits", args.rebuild)[0]), "students")
