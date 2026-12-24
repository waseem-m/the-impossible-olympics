"""Build compact overnight evidence from immutable training and evaluation receipts."""
import argparse
import csv
from itertools import chain
from pathlib import Path
import shutil
from statistics import fmean

from archive_store import artifacts
from tier1.common import read, save, sha, write_csv

FIT_NAMES=("a","gae","gae-long","leap","rate","rate-long","reuse","clip","anchor","switch","headroom","switch-stress","joint-target",
           "hurdle-access-v4","self-starts","academy-access","cat-v3","cat-timing","pace","pace-long","pace-long-v2","hardware","finalists","finalists-v2","hurdle-stress","hurdle-stress-v2","endpoint-bridge","replay","replay-v2","replay-fast","confirm","position","cat","cat-v2","hurdle-access",
           "hurdle-access-v2","hurdle-access-v3")
POOL_NAMES=("a","gae","gae-long","leap","rate","rate-long","reuse","clip","anchor")


def csvs(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def get_age(dir, p):
    return int(dir.name.removeprefix("age-")) if dir.name.startswith("age-") else int(p.stem)


def fit_checkpoints(path):
    for checkpoint in sorted(path.iterdir()):
        if checkpoint.name.startswith("age-") and (checkpoint/"complete.json").is_file():
            meta=read(checkpoint/"complete.json")
            desired=meta.get("policy",meta.get("checkpoint",meta.get("sha256")))
            p=checkpoint/"policy.pt"
            r=checkpoint/("resume.pt" if (checkpoint/"resume.pt").is_file() else "recovery.pt")
            assert p.is_file() and desired==sha(p),str(p)
            yield get_age(checkpoint,p),p,desired,(meta.get("resume") or meta.get("state_sha256")),r
        elif checkpoint.suffix==".pt" and checkpoint.stem.isdigit():
            r=checkpoint.with_name(checkpoint.stem+"-recovery.pt")
            receipt=r.with_suffix(".json")
            data=read(receipt) if receipt.is_file() else {}
            digest=sha(checkpoint)
            assert not data or data["weights"]==digest
            yield get_age(path,checkpoint),checkpoint,digest,data.get("sha256"),r


def worker_rows(name,root):
    paths = list(root.iterdir()) if name!="self-starts" else [p for mode in ("self","borrowed") for p in (root/mode).glob("*")]
    for path in sorted(paths):
        if not path.is_dir():
            continue
        complete,d=path/"done.json",{}
        if complete.is_file():
            d=read(complete)
        check=list(fit_checkpoints(path))
        if not check and not (path/"origin.json").is_file():
            continue
        registration=next((p for p in (path/"origin.json",path/"config.json") if p.is_file()),None)
        rng_clock=d.get("optimizer_seconds",d.get("optimizer_s"))
        # Earlier calculation subtracted through a mutable restored dictionary.
        # Recompute from immutable snapshots without editing the raw receipt.
        if name in ("a","rate-long") and check and d:
            import torch
            last=max(check,key=lambda r:r[0])[-1]
            if name=="a":
                from tier1_improvement.earth_extensions import INITIAL
                origin=INITIAL/"motor"/path.name/"age-225/resume.pt"
            else:
                origin=root.parent/"overnight-rate"/path.name/"age-750/resume.pt"
            x,y=(torch.load(p,weights_only=True,map_location="cpu")["totals"]["optimizer_s"]
                 for p in (last,origin))
            rng_clock=x-y
            assert rng_clock>0
        res=path/"resume-validation.json"
        r=read(res) if res.is_file() else {}
        yield dict(study=name,job=(str(path.relative_to(root)) if name=="self-starts" else path.name),done=complete.is_file(),registered=d.get("complete",None),
                   age=d.get("age",max((x[0] for x in check),default=None)),
                   train_commands=d.get("new_commands",d.get("commands",
                                   3000*d["age"] if name in ("switch","headroom","joint-target","pace") and d else None)),
                   verification_commands=d.get("verification_commands",0),
                   prefix_replay_commands=d.get("replay_cost",0),teacher_rows=d.get("teacher_rows",0),
                   worker_seconds=d.get("seconds"),optimizer_seconds=rng_clock,
                   verification_seconds=d.get("verification_seconds",r.get("seconds")),
                   registration_sha256=sha(registration) if registration else None,
                   receipt_sha256=sha(complete) if complete.is_file() else None,
                   verification_sha256=sha(res) if res.is_file() else None,
                   train_path=str(path),exposure=d.get("exposure",d.get("targets")))


def csv_manifest(name,path,dev,out):
    src=read(path/"registration.json") if (path/"registration.json").is_file() else {}
    artifacts=[]
    for filename in ("summary.csv","panels.csv","development.csv","independent.csv","dev.csv","test.csv","gae.csv","pace.csv","alternate-speed-reference.csv"):
        p=path/filename
        if p.is_file():
            target=f"{name}-{filename}"
            shutil.copyfile(p,out/target)
            artifacts.append(dict(export=target,sha256=sha(p)))
    if (path/"selection.json").is_file():
        p=path/"selection.json"
        selected=[dict(name=r["name"],age=r["age"],sha256=r["sha256"]) for r in read(p)]
        save(out/f"{name}-selected.json",selected)
    if dev:
        raw=[p for p in sorted(path.glob("*.json")) if p.name in
             {"dev.json","test.json","development.json","independent.json","gae-new-scores.json","pace-new-scores.json"}]
        receipts=[dict(path=str(p),sha256=sha(p)) for p in raw]
    else:
        receipts=[]
    extra={}
    for filename in ("preflight-registration.json","preflight.json","calibration.json","bank.json","sealed-tests.json","complete.json","receipt.json"):
        p=path/filename
        if p.is_file():
            extra[filename]=sha(p)
            if filename in ("preflight.json","calibration.json","bank.json","receipt.json") and p.stat().st_size<=65536:
                shutil.copyfile(p,out/f"{name}-{filename}")
    keys={k:src[k] for k in ("kind","code","started","development","independent","age","ages","common")
          if k in src}
    timeworkers=0.
    measured=False
    if dev:
        for p in raw:
            groups=read(p)
            for r in groups:
                elapsed=r.get("worker_seconds",r.get("seconds"))
                if elapsed is not None:
                    timeworkers+=elapsed
                    measured=True
    return dict(path=str(path),descriptors=keys,receipt_files=extra,raw=receipts,exports=artifacts,
                scored_worker_seconds=round(timeworkers,2) if measured else None,
                registration_sha256=sha(path/"registration.json") if (path/"registration.json").is_file() else None)


def paired_tables(out,fit_regs,eval_roots):
    results=[]
    for kind in POOL_NAMES:
        path=out/f"{kind}-summary.csv"
        if not path.is_file():
            continue
        rows=csvs(path)
        group={(r["name"],r["age"]):r for r in rows if r["split"]=="independent"}
        checked=read(eval_roots[kind]/"independent.json")
        raw={(r["item"]["name"],str(r["item"]["age"])):r["rows"] for r in checked}
        legal="legal" if kind.startswith("gae") else "survive"
        reference=lambda x: None
        if kind=="a":
            reference=lambda x: x.replace("cell2","cell0").replace("cell3","cell1") if "cell2" in x or "cell3" in x else None
        elif kind.startswith("gae"):
            reference=lambda x: "fixed-"+x if not x.startswith("fixed-") else None
        elif kind=="leap":
            reference=lambda x: x.replace("low-","native-seed-") if x.startswith("low-") else None
        elif kind=="anchor":
            reference=lambda x: "mean-0.0-"+x.rsplit("-",1)[-1] if x.startswith(("mean-0.1","mean-0.3")) else None
        elif kind=="rate-long":
            reg=read(Path(fit_regs[kind]))
            pair={p["treatment"]:p["control"] for p in reg["selected"]["pairs"]}
            reference=pair.get
        elif kind=="rate":
            reference=lambda x: "rate-0.0001-0-"+x.rsplit("-",1)[-1] if x.startswith("rate-") and not x.startswith("rate-0.0001-0") else None
        elif kind=="reuse":
            reference=lambda x: "batch-150-epochs-10-"+x.rsplit("-",1)[-1] if x.startswith("batch-") and not x.startswith("batch-150-epochs-10") else None
        elif kind=="clip":
            reference=lambda x: x.replace("ratio-0.15","ratio-0.2") if x.startswith("ratio-0.15") else None
        for (_,age),row in group.items():
            control=reference(row["name"])
            if not control or "last" not in row["role"]:
                continue
            match=group.get((control,age))
            if match is None or "last" not in match["role"]:
                continue
            assert row["n"]==match["n"]
            pair=list(zip(raw[row["name"],age],raw[control,age],strict=True))
            assert all((x["key"],x.get("panel"),x["start"])==(y["key"],y.get("panel"),y["start"]) for x,y in pair)
            joint=[(x,y) for x,y in pair if x[legal] and y[legal]]
            results.append(dict(study=kind,arm=row["name"],control=control,age=age,n=row["n"],
                  finishes=row["finishes"],control_finishes=match["finishes"],
                  finish_delta=int(row["finishes"])-int(match["finishes"]),
                  arm_only=sum(x[legal] and not y[legal] for x,y in pair),
                  control_only=sum(y[legal] and not x[legal] for x,y in pair),joint_finishes=len(joint),
                  metres_delta=round(fmean(x["metres"]-y["metres"] for x,y in pair),3),
                  jointly_legal_seconds_delta=(round(fmean(x["time"]-y["time"] for x,y in joint),4)
                                               if joint and legal=="legal" else None),
                  checkpoint=row["checkpoint"],control_checkpoint=match["checkpoint"]))
    if results:
        write_csv(out/"fixed-matched-pairs.csv",results)


def curves(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels=[]
    for kind in POOL_NAMES:
        file=out/f"{kind}-summary.csv"
        if not file.is_file():
            continue
        rows=csvs(file)
        groups={}
        for r in rows:
            if r["split"]=="development" and r["age"]:
                label,_,seed=r["name"].rpartition("-")
                if kind.startswith("gae"):
                    label, _, arm=r["name"].rpartition("-")
                    label=("fixed" if label.startswith("fixed-") else "reheat")+"/"+arm
                groups.setdefault(label,{}).setdefault(int(r["age"]),[]).append(
                    100*int(r["finishes"])/int(r["n"]) if kind.startswith("gae") else float(r["distance"]))
        panels.append((kind,groups))
    if not panels:
        return
    fig, grid=plt.subplots((len(panels)+1)//2,2,figsize=(11,3.3*((len(panels)+1)//2)),layout="constrained",squeeze=False)
    for (name,curves),ax in zip(panels,grid.flat):
        for label,curve in sorted(curves.items()):
            ages=sorted(curve)
            vals=[fmean(curve[a]) for a in ages]
            ax.plot(ages,vals,marker=".",label=label.removeprefix("rate-").removeprefix("batch-"))
        ax.set(title=dict(a="A · discount × trace",gae="B · hurdle rate schedule",leap="Leap · lower rate",
                          rate="PPO · rate and normalization",reuse="PPO · batch and passes",
                          clip="PPO · clipping",anchor="Leap · frozen mean anchor",
                          **{"rate-long":"PPO · selected long contrast","gae-long":"B · longer follow-through"})[name],
               xlabel="PPO update",ylabel="Legal finishes (%)" if name.startswith("gae") else "Earth distance (m)")
        ax.legend(fontsize=7,ncol=2)
        ax.grid(True,alpha=.25)
    for ax in list(grid.flat)[len(panels):]:
        ax.set_axis_off()
    fig.savefig(out/"development.png",dpi=150)
    plt.close(fig)



def physical_curves(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels=(
        ("joint-target","development","metres","Joint targets","Earth distance (m)"),
        ("pace","development","metres","Velocity tracking","Earth distance (m)"),
        ("hurdle-access-v4","development","finishes","Hurdle practice access","Legal finishes (%)"),
        ("switch","development","metres","Switch timing","Changed-law distance (m)"),
        ("cat-v3","dev","corrected","Cat upright credit","Fall-aware distance (m)"),
        ("cat-timing","development","corrected","Cat timing","Fall-aware distance (m)"),
    )
    available=[t for t in panels if (out/f"{t[0]}-{t[1]}.csv").is_file()]
    if not available:
        return
    fig,axes=plt.subplots((len(available)+1)//2,2,figsize=(11,3*((len(available)+1)//2)),
                         layout="constrained",squeeze=False)
    for ax,(study,split,value,title,ylabel) in zip(axes.flat,available):
        data={}
        for row in csvs(out/f"{study}-{split}.csv"):
            if not row["age"] or row.get("panel","pooled")!="pooled":
                continue
            if study in ("switch","cat-v3","cat-timing") and row.get("event")=="earth":
                continue
            label=row.get("variant") or row["name"].split("-",1)[-1]
            score=float(row[value])
            if value=="finishes":
                score=100*score/int(row["n"])
            data.setdefault(label,{}).setdefault(int(row["age"]),[]).append(score)
        for label,values in sorted(data.items()):
            ages=sorted(values)
            ax.plot(ages,[fmean(values[a]) for a in ages],marker=".",label=label)
        ax.set(title=title,xlabel="PPO update",ylabel=ylabel)
        ax.legend(fontsize=8)
        ax.grid(True,alpha=.25)
    for ax in list(axes.flat)[len(available):]:
        ax.set_axis_off()
    fig.savefig(out/"development-physical.png",dpi=150)
    plt.close(fig)


def total_commands(out,name):
    p=out/f"{name}-summary.csv"
    if p.is_file():
        return sum(int(x["commands"]) for x in csvs(p))
    # Other scorers put each event/panel on one row, with no repeated pooled view in a total.
    return sum(int(x["commands"]) for f in ("development","independent","dev","test")
               for p in [out/f"{name}-{f}.csv"] if p.is_file() for x in csvs(p) if x.get("panel")!="pooled")


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    base=artifacts()
    roots={name:base/f"overnight-{name}" for name in FIT_NAMES if (base/f"overnight-{name}").is_dir()}
    candidates={name:base/("overnight-eval-a-v2" if name=="a" else f"overnight-eval-{name}") for name in POOL_NAMES}
    soups={name:p for name,p in candidates.items() if p.is_dir()}
    # Evaluation and fit use distinct directories for archived PPO forks.
    info={}
    for n,p in roots.items():
        info[n]=dict(fit=csv_manifest(n,p,n not in POOL_NAMES,out))
        if n in soups:
            info[n]["evaluation"]=csv_manifest(n,soups[n],True,out)
    workers=list(chain.from_iterable(worker_rows(n,p) for n,p in roots.items()))
    if workers:
        write_csv(out/"workers.csv",workers)
    checkpoint_index=[]
    for row in workers:
        for age,path,digest,recovery,rpath in fit_checkpoints(Path(row["train_path"])):
            checkpoint_index.append(dict(study=row["study"],job=row["job"],age=age,path=str(path),sha256=digest,
                                         recovery_sha256=recovery,recovery_path=str(rpath) if recovery else None))
    if checkpoint_index:
        write_csv(out/"checkpoints.csv",checkpoint_index)
    costs=[]
    for n,p in roots.items():
        fs=read(p/"complete.json") if (p/"complete.json").is_file() else {}
        es=read(soups[n]/"complete.json") if n in soups and (soups[n]/"complete.json").is_file() else {}
        ws=[r for r in workers if r["study"]==n]
        costs.append(dict(study=n,completed_workers=sum(r["done"] for r in ws),counted_workers=len(ws),
                          new_commands=sum(r["train_commands"] or 0 for r in ws),
                          verification_commands=sum(r["verification_commands"] for r in ws),
                          scorer_commands=(fs["gae_new_eval_commands"]+fs["pace_new_eval_commands"]
                                           if n=="endpoint-bridge" and fs else total_commands(out,n)),
                          scorer_worker_seconds=(info[n]["evaluation"]["scored_worker_seconds"] if n in soups
                                                 else info[n]["fit"]["scored_worker_seconds"]),
                          prefix_replay_commands=sum(r["prefix_replay_commands"] for r in ws),
                          teacher_rows=sum(r["teacher_rows"] for r in ws),
                          worker_seconds=round(sum(r["worker_seconds"] or 0 for r in ws),2),
                          workflow_wall_seconds=fs.get("seconds"),separate_scoring_wall_seconds=es.get("seconds")))
    if costs:
        write_csv(out/"costs.csv",costs)
    calibration=[]
    for n in ("anchor","a","gae","gae-long","rate-long","pace-long-v2"):
        if n not in roots:
            continue
        for p in sorted(roots[n].iterdir()):
            for name in ("calibration","resume-validation"):
                f=p/(name+".json")
                if f.is_file():
                    calibration.append(dict(study=n,job=p.name,type=name,receipt=read(f),path=str(f),sha256=sha(f)))
    save(out/"verification.json",calibration)
    if "leap" in roots and "anchor" in roots:
        import torch
        from tier1.common import of_state
        parity=[]
        for seed in (190461,190462):
            plain=roots["leap"]/f"low-{seed}"
            padding=roots["anchor"]/f"mean-0.0-{seed}"
            for p in sorted(plain.glob("age-*")):
                a,b=p/"policy.pt",padding/p.name/"policy.pt"
                if a.is_file() and b.is_file():
                    x,y=(of_state(torch.load(f,weights_only=True)) for f in (a,b))
                    assert x==y
                    parity.append(dict(seed=seed,age=int(p.name[4:]),tensors=x,
                                       plain=sha(a),equal_work_control=sha(b)))
        if parity:
            write_csv(out/"zero-anchor-parity.csv",parity)
    hardware=roots.get("hardware")
    if hardware and (hardware/"complete.json").is_file():
        shutil.copyfile(hardware/"complete.json",out/"hardware.json")
    paired_tables(out,{n:p/"registration.json" for n,p in roots.items()},soups)
    curves(out)
    physical_curves(out)
    save(out/"provenance.json",info)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.out)
