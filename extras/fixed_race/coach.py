"""Matched Biped hurdle layout continuation, gated on development evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from hpo import design
from hpo import fit as fitting
from hpo.preflight import equal
from overnight import hurdle_access
from refinement.evaluation import records
from tier1.common import read, save, sha, stamp
from tier1.obstacles import Track
from . import courses
from .study import CLOSE, batch, cases, format_job, safe_resources


SEEDS=(207731,207732,207733)
MID=1_572_864
END=3_145_728
GROUP=("biped","hurdles")
PARENT="horizon/wide/1536"


class LayoutPractice(fitting.WholeHurdle):
    def __init__(self,spec,lane):
        super().__init__(spec,lane,{})
        self.randomized=spec["arm_name"]=="randomized"

    def reset(self,**kwargs):
        if not self.randomized:
            return super().reset(**kwargs)
        with patch.object(hurdle_access,"ordinary",self.layout):
            return super().reset(**kwargs)

    @staticmethod
    def layout(body,key,panel):
        return courses.hurdles(key+827301,body,"ordinary" if panel in ("ordinary","spacing") else "hard")

    def __setstate__(self,data):
        if not data["randomized"]:
            super().__setstate__(data)
            return
        vars(self).update(data)
        self.space=Track("biped",self.spec["parent"]["recipe"])
        if hasattr(self,"active"):
            with patch.object(hurdle_access,"ordinary",self.layout):
                hurdle_access.replay(self.space,self.key,self.panel,self.active)


def environment(job,lane):
    spec=dict(parent=job["parent"],seed=job["seed"],arm="whole",arm_name=job["layout_arm"])
    return fitting.Counted(LayoutPractice(spec,lane))


def run(path,end,cutoff,pause):
    with patch.object(fitting,"make_environment",environment):
        fitting.fit(path,end,cutoff,pause)


def preflight(out, spec):
    if (out/"exact.json").exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    stride=spec["cfg"]["lanes"]*spec["cfg"]["steps"]
    for variant in ("familiar","randomized"):
        root=out/variant
        for case in ("split","whole"):
            save(root/case/"job.json",dict(spec,layout_arm=variant),replace=True)
        run(root/"split",stride,1e20,root/"pause")
        run(root/"split",2*stride,1e20,root/"pause")
        run(root/"whole",2*stride,1e20,root/"pause")
        a,b=[torch.load(root/p/f"state-{2*stride}.pt",weights_only=False) for p in ("split","whole")]
        for key in ("policy","optimizer","random","torch","updates","age"):
            assert equal(a[key],b[key]),(variant,key)
        np.testing.assert_array_equal(a["obs"],b["obs"])
        np.testing.assert_array_equal(a["physics"],b["physics"])
        np.testing.assert_array_equal(a["starts"],b["starts"])
        np.testing.assert_array_equal(a["numpy"][1],b["numpy"][1])
    save(out/"exact.json",dict(arms=["familiar","randomized"],continuation="exact",at=stamp()))


def eligible(archive):
    calibration=read(archive/"calibration.json")["biped-hurdles"]
    early=read(archive/"early-validation.json")["results"]["biped-hurdles"]
    rows=[r for r in early["ranked"] if r["name"]==PARENT]
    if len(rows)!=1 or early["reference"]!=PARENT:
        return False
    parent=rows[0]
    # Enable the targeted pilot only if the reliable frontier anchor degrades
    # on hard layouts in development, and has enough ordinary competence to preserve.
    roster=read(archive/"registration.json")["historical"]
    matches=[v for i,v in calibration["counts"][str(calibration["line"])].items()
             if roster[i]["checksum"]==parent["checkpoint"]]
    return (parent["score"][0]>=.80 and len(matches)==1
            and matches[0]["ordinary"]-matches[0]["hard"]>=3)


def campaign(archive):
    out=archive/"geometry-pilot"
    if (out/"decision.json").exists() and not read(out/"decision.json")["admitted"]:
        return
    enough=time.time()+4*3600<CLOSE and safe_resources(archive) and shutil.disk_usage(archive).free>=design.FLOORS[1]+3*2**30
    if not (out/"decision.json").exists():
        save(out/"decision.json",dict(admitted=bool(enough and eligible(archive)),at=stamp(),
             readiness_sha=sha(archive/"early-validation.json"),parent=PARENT,seeds=SEEDS,
             ages=[MID,END],arms=["familiar","randomized"]))
    if not read(out/"decision.json")["admitted"]:
        return
    parent=records((PARENT,))[PARENT]
    cfg=design.recipe("wide")
    base=dict(family="wide",method="whole",cfg=cfg,parent=parent)
    preflight(out/"preflight",dict(base,seed=SEEDS[0]))
    pause=out/"pause"
    cutoff=CLOSE-2*3600
    calibration=read(archive/"calibration.json")["biped-hurdles"]
    with ProcessPoolExecutor(6,mp_context=get_context("spawn")) as pool:
        for age in (MID,END):
            running=[]
            for seed in SEEDS:
                for arm in ("familiar","randomized"):
                    path=out/"runs"/f"{seed}-{arm}"
                    job=path/"job.json"
                    if not job.exists():
                        save(job,dict(base,seed=seed,layout_arm=arm))
                    if not (path/f"policy-{age}.json").exists():
                        running.append(pool.submit(run,path,age,cutoff,pause))
            while any(not f.done() for f in running):
                if not safe_resources(archive):
                    pause.touch()
                time.sleep(10)
            for f in running:
                f.result()
            if pause.exists():
                pause.unlink()
            paths=sorted((out/"runs").glob(f"*/policy-{age}.json"))
            if len(paths)!=2*len(SEEDS):
                print("Matched checkpoint incomplete; restart this pilot to continue",flush=True)
                return
            # Seal both arms before opening the reserved later panel at the final age.
            split="later" if age==END else "validation"
            label=f"score-{age}"
            if not (out/f"seal-{age}.json").exists():
                save(out/f"seal-{age}.json",dict(at=stamp(),split=split,
                     checkpoints={p.parent.name:read(p)["sha"] for p in paths}))
            keys=cases(split,(("ordinary",96 if age==END else 36),("hard",48 if age==END else 12)),
                       offset=700 if age!=END else 0)
            profiles=[(p.parent.name,dict(parent,weights=str(p.with_suffix(".pt")),checksum=read(p)["sha"],
                                          activation=cfg["activation"])) for p in paths]
            profiles.append(("frozen-parent",parent))
            batch(out,pool,[format_job(out,label,GROUP,i,r,keys,calibration["line"],calibration["cap"])
                            for i,r in profiles],6)
            from .report import metric,paired
            summaries={}
            for i,_ in profiles:
                receipt=out/label/"biped-hurdles"/f"{i}.json"
                if receipt.is_file():
                    summaries[i]=read(receipt)["rows"]
            if len(summaries)==len(profiles):
                paired_rows=[dict(seed=seed,**paired(summaries[f"{seed}-randomized"],summaries[f"{seed}-familiar"]))
                             for seed in SEEDS]
                save(out/f"summary-{age}.json",dict(arms={i:metric(r) for i,r in summaries.items()},
                                                   paired_seeds=paired_rows),replace=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--preflight",type=Path)
    args=parser.parse_args()
    if args.preflight:
        preflight(args.preflight,dict(family="wide",method="whole",cfg=design.recipe("wide"),
                                     parent=records((PARENT,))[PARENT],seed=SEEDS[0]))
    else:
        campaign(args.archive)
