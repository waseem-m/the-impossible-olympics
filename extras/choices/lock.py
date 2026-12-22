"""Finalize every stopping policy and temperature *without reading* the evaluation block."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from choices import candidates as fit,core as c,refine as r,combine as m
from choices.recheck import independently

CONTROL = ("parent","clock","extra80","extra320")
FINAL = ("reached","advice","exact","winner","clock-reached")
TWO = ("bridge","restart")
CHECKS = tuple(k+"64" for k in FINAL)
METHODS = CONTROL+CHECKS+FINAL+TWO
LABELS = tuple((mode+"-" if mode=="clock" else "")+name for mode,name,_ in fit.ORDINARY)
SOURCE = Path(__file__).parent
assert LABELS==FINAL and len(set(METHODS))==len(METHODS)


def inputs(group):
    return "clock" if group.startswith("clock") else "state"


def check_teacher(folder,root,v,seeds,tiny):
    """Read the GPU fit receipts and verify selected roots, all practice scores and initial weights."""
    meta = json.loads((folder/"receipt.json").read_text())
    assert meta["tiny"]==tiny and tuple(meta["seeds"])==seeds and meta["locks"]==fit.registration()
    assert meta["source"]==c.sha(root/"grid/selection.json") and meta["no_tilt"]<1e-12
    for k,h in meta["files"].items():
        assert c.sha(folder/k)==h
    one = folder/"single"
    details = json.loads((one/"receipt.json").read_text())
    assert details["checkpoints"]==meta["ages"] and details["rate"]==.003
    assert details["entries"]==[[seed,*entry] for entry in fit.ORDINARY for seed in seeds]
    assert details["presentations"]==meta["ages"][-1]*768*20
    assert tuple(meta["ages"])==((0,8,16) if tiny else fit.MARKS)
    assert meta["cut"]==(8 if tiny else 128)
    archive = {}
    with np.load(one/"policies.npz",allow_pickle=False) as z:
        w = [z[f"p{k}"] for k in range(6)]
        assert np.isfinite(z["trace"]).all()
        picked = z["picks"]
    logs = r.read_rows(one/"practice.csv")
    assert len(logs)==len(details["entries"])*3
    for i,k in enumerate(("initial","middle","last")):
        state = [torch.from_numpy(weights[i]) for weights in w]
        a,b,d,e = c.assess(state,details["entries"],v)
        np.testing.assert_array_equal(picked[i],a)
        for j,(s,mode,kind,temp) in enumerate(details["entries"]):
            tag = ("clock-" if mode=="clock" else "")+kind
            line = logs[len(a)*i+j]
            assert int(line["seed"])==s and line["student"]==kind and float(line["temperature"])==temp
            assert int(line["step"])==meta["ages"][i]
            assert float(line["metres"])==b[j] and float(line["shuffled"])==d[j]
            np.testing.assert_allclose(float(line["expected"]),e[j],rtol=0,atol=1e-8)
            if k=="initial":
                parent = r.parents(root,[(s,mode)],v)
                assert all(torch.equal(p[0],q[j]) for p,q in zip(parent,state,strict=True))
                tag = "clock" if mode=="clock" else "parent"
            elif k=="middle":
                tag += "64"  # The small integration check uses step eight as a stand-in.
            archive[s,tag] = [p[j] for p in state]
    with np.load(folder/"staged.npz",allow_pickle=False) as z:
        w = [torch.from_numpy(z[f"p{k}"]) for k in range(6)]
        assert np.isfinite(z["trace"]).all()
        logs = r.read_rows(folder/"staged.csv")
        entries = [(s,"state",kind,a1,b1) for kind,a1,b1 in fit.SPLIT for s in seeds]
        a,b,_,e = c.assess(w,entries,v)
        np.testing.assert_array_equal(a,z["picks"])
        for j,(line,(s,_,kind,left,right)) in enumerate(zip(logs,entries,strict=True)):
            assert int(line["seed"])==s and line["student"]==kind
            assert float(line["before"])==left and float(line["after"])==right
            assert float(line["metres"])==b[j]
            np.testing.assert_allclose(float(line["expected"]),e[j],rtol=0,atol=1e-8)
            archive[s,kind] = [p[j] for p in w]
    return archive


def extra(archive,folder,root,seeds,tiny):
    costs = []
    for s in seeds:
        p = folder/str(s)
        proof = json.loads((p/"receipt.json").read_text())
        _,parent = r.base(root/"grid","state",s)
        assert proof["initial"]==parent["final"] and proof["seed"]==s
        assert proof["source"]==c.sha(SOURCE/"continued.py")
        assert proof["settings"]==dict(parent["settings"],seed=s+200000)
        assert c.sha(p/"progress.csv")==proof["log"] and c.sha(p/"selected.npz")==proof["counts"]
        marks = (1,2) if tiny else (80,320)
        track = r.read_rows(p/"progress.csv")
        assert len(track)==marks[-1]
        with np.load(p/"selected.npz",allow_pickle=False) as z:
            for k,age,label in zip(proof["steps"],marks,CONTROL[2:],strict=True):
                assert k["rollouts"]==age and k["decisions"]==2048*age
                assert k["queries"]==int(z[str(age)].sum())==int(track[age-1]["queries"])
                assert k["distinct"]==int((z[str(age)]>0).sum())
                assert k["updates"]==48*age and k["presentations"]==k["updates"]*256
                file = p/f"{age}.pt"
                assert c.sha(file)==k["file"]
                tensors = torch.load(file,map_location="cpu",weights_only=True)
                archive[s,label] = [tensors[n] for n in r.WEIGHTS]
                costs.append(dict(seed=s,method=label,**k,seconds=track[age-1]["seconds"],
                                  cpu_all=proof["cpu"],source=proof["initial"]))
    return costs


def write_lock(root,teacher,continued,dest,tiny):
    seeds = r.SEEDS[:1] if tiny else r.SEEDS
    _,v = r.prerequisites(root)
    archive = check_teacher(teacher,root,v,seeds,tiny)
    costs = extra(archive,continued,root,seeds,tiny)
    dest.mkdir(parents=True,exist_ok=False)
    receipt = dict(tiny=tiny,methods=list(METHODS),seeds=seeds,logic=c.sha(Path(__file__)),
                   training=fit.registration(),root=c.sha(root/"grid/selection.json"),
                   clocks=json.loads((root/"grid/selection.json").read_text())["best"],
                   teacher=c.sha(teacher/"receipt.json"),
                   continued={s:c.sha(continued/str(s)/"receipt.json") for s in seeds},
                   temperature={},practice={})
    assert len(archive)==len(seeds)*len(METHODS)
    arrays = {}
    rows = []
    for k in METHODS:
        mode = inputs(k)
        entries = [(s,mode) for s in seeds]
        w = [torch.stack(p) for p in zip(*(archive[s,k] for s in seeds))]
        picks,values,sharp = m.score(w,entries,v)
        temps = sharp.mean(0)
        receipt["temperature"][k] = m.TEMPS[np.argmin(temps)]
        receipt["practice"][k] = float(values.mean())
        x = v.tensors([mode],"cpu")[0][0]
        for j,s in enumerate(seeds):
            select,expected = independently(archive[s,k],x,v.active,v.costs)
            np.testing.assert_array_equal(select,picks[j])
            np.testing.assert_allclose(expected.mean(),sharp[j,m.TEMPS.index(1.)],rtol=0,atol=2e-5)
            rows.append(dict(method=k,mode=mode,seed=s,metres=values[j],
                             **{f"at_{t:g}":d for t,d in zip(m.TEMPS,sharp[j])}))
        arrays[k+"/actions"] = picks
        for i,p in enumerate(w):
            assert torch.isfinite(p).all()
            arrays[k+"/"+str(i)] = p.numpy()
        print(k,round(values.mean(),3),receipt["temperature"][k],flush=True)
    r.write(dest/"costs.csv",costs)
    r.write(dest/"practice.csv",rows)
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    receipt["files"] = {p.name:c.sha(p) for p in sorted(dest.iterdir())}
    (dest/"selection.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    for key in ("root","teacher","continued","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("--tiny",action="store_true")
    args = p.parse_args()
    write_lock(args.root,args.teacher,args.continued,args.dest,args.tiny)
