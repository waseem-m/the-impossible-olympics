"""Combine timing feedback and memory on practice starts only. Never read either evaluation."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import numpy as np
import torch
from torch.nn import functional as F

from choices import core as c, access, outcomes as out, refine, recheck
from rival import archive as ar, evaluate as ev

HERE = Path(__file__).parent
DEST = HERE/"evidence/second"
SOURCE = HERE/"evidence/locked"
SIGNALS = ("reached","exact")
ALPHA = {"new":0.,"memory03":.3,"memory3":3.,"memory30":30.,"mixed":None}
MEMORY = ("memory03","memory3","memory30")
MARKS = (0,16,64,128,256)
PILOTS = tuple(range(7101,7105))
LIMIT = 192


def methods(seeds=PILOTS):
    return list(product(SIGNALS,ALPHA,seeds))


def stamp():
    return {p.name:c.sha(p) for p in (Path(__file__),HERE/"SECOND.md",Path(c.__file__),
            Path(access.__file__),Path(refine.__file__),Path(recheck.__file__),Path(out.__file__),
            ar.ARCHIVE/"receipt.json",SOURCE/"selection.json")}


def cut(table,indices):
    return c.Races(*(x[indices] for x in (table.keys,table.costs,table.active,table.features)))


def data():
    _,config = ar.inspect()
    old = c.read(ar.ARCHIVE/"leg-school.npz",c.SCHOOL)
    saved = {n:c.read(ar.ARCHIVE/f"{n}-practice.npz",c.PRACTICE) for n in ("leg","all")}
    practice = {n:cut(t,slice(LIMIT,None)) for n,t in saved.items()}
    train = [cut(t,slice(LIMIT)) for t in (old,saved["all"])]
    assert not (set(train[0].keys)&set(train[1].keys))
    for dataset in train:
        assert not (set(dataset.keys)&set(practice["all"].keys))
    info,actors = out.actors(SOURCE,False)
    assert tuple(info["seeds"])==tuple(refine.SEEDS)
    return train,practice,actors["parent"],config["best"]


def inherited(entries,actors):
    idx = [refine.SEEDS.index(seed) for _,_,seed in entries]
    return [p[idx].clone() for p in actors]


def waiting(logits,alive):
    """Probability that the decision can be made. No credit for falling while waiting."""
    h = logits.sigmoid()*alive
    before = torch.cat((torch.ones_like(h[:,:,:1]),(1.-h[:,:,:-1]).cumprod(-1)),-1)
    return before*alive


def teacher_kl(student,teacher,reach):
    """Chain rule for KL over the distribution of actual first choices."""
    assert not teacher.requires_grad and not reach.requires_grad
    penalty = F.softplus(student)-F.softplus(teacher)-teacher.sigmoid()*(student-teacher)
    return (reach*penalty).sum(-1).mean(-1)


@torch.no_grad()
def feedback(logits,alive,distance):
    shape = (len(logits),1,1)
    zero = torch.zeros(shape,device=logits.device,dtype=torch.bool)
    temp = torch.full(shape,8.,device=logits.device)
    return refine.targets(logits,alive,distance,temp,zero,~zero,zero)


def objective(logits,alive,distance,exact,targets):
    y,w = targets
    mimic = (F.binary_cross_entropy_with_logits(logits,y,reduction="none")*w).sum((1,2))
    expected = (c.law(logits,alive)*distance).sum(-1).mean(-1)
    return torch.where(exact,expected/20,mimic),expected


def optimize(states,entries,train,device,marks):
    # All rows see the same sensor inputs. Only mixed rows can read past distances.
    old,new = train
    count = len(entries)
    x,alive,y = new.tensors(["state"]*count,device)
    z,was,history = old.tensors(["state"]*count,device)
    w = [v.to(device).detach().clone().requires_grad_(True) for v in states]
    with torch.no_grad():
        anchor = c.logits(w,z)
        reach = waiting(anchor,was)
    mix = torch.tensor([i for i,(_,task,_) in enumerate(entries) if task=="mixed"],device=device)
    anchors = [ALPHA[task] or 0. for _,task,_ in entries]
    assert mix.numel()>0 and len(anchors)==count
    scale = torch.tensor(anchors,dtype=torch.float32,device=device)
    exact = torch.tensor([signal=="exact" for signal,_,_ in entries],device=device)
    old_exact = exact.index_select(0,mix)
    optim = torch.optim.Adam(w,lr=.003,eps=1e-5)
    checkpoints,progress = [],[]
    for step in range(marks[-1]+1):
        if step in marks:
            checkpoints.append([p.detach().clone() for p in w])
        if step==marks[-1]:
            break
        fresh = c.logits(w,x)
        old_logits = c.logits(w,z)
        two = old_logits.index_select(0,mix)
        if step%8==0:
            labels = feedback(fresh,alive,y)
            targets = feedback(two,was,history)
        new_loss,metres = objective(fresh,alive,y,exact,labels)
        extra,_ = objective(two,was,history,old_exact,targets)
        keep = teacher_kl(old_logits,anchor,reach)/c.N
        old_loss = (scale*keep).index_copy(0,mix,extra)
        loss = new_loss+old_loss
        optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        norm = c.clip(w)
        optim.step()
        progress.append(torch.stack([new_loss.detach(),old_loss.detach(),keep.detach(),metres.detach(),norm]))
    assert all(int(st["step"])==marks[-1] for st in optim.state.values())
    trace = torch.stack(progress).cpu().numpy()
    assert np.isfinite(trace).all() and trace[:,2].min()>-1e-5
    return [[p.cpu() for p in block] for block in checkpoints],trace


def assess(values,races):
    n = len(values[0])
    picked,v,_,prob = c.assess(values,[(0,"state")]*n,races)
    x,active,_ = races.tensors(["state"],"cpu")
    for i in range(n):
        timing,d = recheck.independently([w[i] for w in values],x[0],active.numpy(),races.costs)
        np.testing.assert_array_equal(picked[i],timing)
        np.testing.assert_allclose(d.mean(),prob[i],atol=2.e-5,rtol=0)
        assert v[i]==races.costs[np.arange(len(d)),timing].mean()
    return picked,v,prob


def evaluate(snapshots,entries,marks,practice,fixed):
    assert len(marks)==len(snapshots)
    output = []
    assignments = {}
    for age,group in zip(marks,snapshots,strict=True):
        for runner,tests in practice.items():
            choices,metres,prob = assess(group,tests)
            assignments[f"{runner}/{age}"] = choices.astype(np.uint8)
            seedmap = {}
            for j,(signal,task,seed) in enumerate(entries):
                info = dict(update=age,runner=runner,signal=signal,method=task,seed=seed)
                idx = choices[j]
                output.append(dict(**info,distance=metres[j],sample=prob[j],deadline=np.mean(idx==20)))
                if age==0:
                    if seed in seedmap:
                        np.testing.assert_array_equal(seedmap[seed],idx)
                    seedmap[seed] = idx
    final = marks[-1]
    table = []
    seeds = sorted({s for _,_,s in entries})
    n = len(seeds)
    def info(s,t,runner,age):
        return [w for w in output if (w["signal"],w["method"],w["runner"],w["update"])==(s,t,runner,age)]
    def control(runner):
        t = practice[runner]
        return t.costs[:,fixed[runner]].mean()
    for signal in SIGNALS:
        for task in (*ALPHA,"parent","routed","clock-pair"):
            row = dict(signal=signal,method=task)
            for runner in ("leg","all"):
                parent = task=="parent" or (task=="routed" and runner=="leg")
                key = task if task in ALPHA else "new"
                sample = info(signal,key,runner,0 if parent else final)
                assert len(sample)==n
                for k in ("distance","sample","deadline"):
                    result = np.mean([s[k] for s in sample])
                    if task=="clock-pair":
                        result = control(runner) if k!="deadline" else int(fixed[runner]==20)
                    row[runner+"_"+k] = result
            row["equal"] = (row["leg_distance"]+row["all_distance"])/2
            table.append(row)
    selection = choose(table)
    return dict(learning=output,screen=table,decision=selection),assignments


def choose(rows):
    answers = []
    for signal in SIGNALS:
        options = {r["method"]:r for r in rows if r["signal"]==signal}
        best = min(MEMORY,key=lambda m:options[m]["equal"])
        parent = options["parent"]
        for m in (best,"mixed"):
            student = options[m]
            gain = parent["all_distance"]-student["all_distance"]
            loss = student["leg_distance"]-parent["leg_distance"]
            net = options["new"]["equal"]-student["equal"]
            answers.append(dict(signal=signal,method=m,switch_gain=gain,relay_loss=loss,vs_new=net,
                                qualify=int(gain>=6 and loss<=2),emphasize=int(gain>=6 and loss<=2 and (m!=best or net>=1))))
    return answers


def run(dest,device,quick=False):
    start,cpu = monotonic(),process_time()
    hardware = c.hardware(device)
    train,practice,parents,fixed = data()
    entries = methods(PILOTS[:1] if quick else PILOTS)
    marks = (0,4) if quick else MARKS
    dest.mkdir(parents=True,exist_ok=False)
    initial = inherited(entries,parents)
    print(hardware,len(entries),"fits",flush=True)
    started = monotonic()
    full,trace = optimize(initial,entries,train,device,marks)
    seconds = monotonic()-started
    print("fit",round(seconds,3),"s",flush=True)
    tables,bins = evaluate(full,entries,marks,practice,fixed)
    for name,rows in tables.items():
        ev.export(dest/(name+".csv"),rows)
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**{f"p{i}":np.stack(w) for i,w in enumerate(zip(*full,strict=True))},
                            **bins,trace=trace)
    record = dict(code=stamp(),seeds=PILOTS[:1] if quick else PILOTS,entries=entries,marks=marks,quick=quick,
                  engine=hardware,steps=marks[-1],optimizer_seconds=seconds,seconds=monotonic()-start,
                  cpu=process_time()-cpu,inputs_each=marks[-1]*LIMIT*c.N,cells_per_table=LIMIT*(c.N+1),
                  extra_labels={k:LIMIT*(c.N+1) if k=="mixed" else 0 for k in ALPHA},
                  files={p.name:c.sha(p) for p in dest.iterdir()})
    (dest/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


def check(dest=DEST,quick=False):
    info = out.load(dest/"receipt.json")
    assert info["code"]==stamp() and info["quick"]==quick
    entries = methods(PILOTS[:1] if quick else PILOTS)
    marks = (0,4) if quick else MARKS
    assert info["entries"]==[list(x) for x in entries] and info["marks"]==list(marks)
    assert info["inputs_each"]==marks[-1]*LIMIT*c.N
    assert all(c.sha(dest/name)==value for name,value in info["files"].items())
    _,practice,parents,fixed = data()
    with np.load(dest/"actors.npz",allow_pickle=False) as z:
        series = [[torch.from_numpy(z[f"p{i}"][j]) for i in range(6)] for j in range(len(marks))]
        assert z["trace"].shape==(marks[-1],5,len(entries)) and np.isfinite(z["trace"]).all()
        for a,b in zip(series[0],inherited(entries,parents),strict=True):
            assert torch.equal(a,b)
        tables,bins = evaluate(series,entries,marks,practice,fixed)
        for name,picks in bins.items():
            np.testing.assert_array_equal(z[name],picks)
    with TemporaryDirectory() as tmp:
        for name,rows in tables.items():
            f = Path(tmp)/(name+".csv")
            ev.export(f,rows)
            assert f.read_bytes()==(dest/f.name).read_bytes()
    print("Verified all",len(entries),"fits on both runners",flush=True)
    print((dest/"decision.csv").read_text())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    if args.run:
        run(args.run,args.device,args.quick)
    check(args.run or DEST,args.quick)
