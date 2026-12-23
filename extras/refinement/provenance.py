"""Bind training, deployment and raw receipts without publishing machine paths."""
from refinement.earth import ARCHIVE

from tier1.common import read, save, sha

# The original correction evaluator did not record HEAD. These revisions
# reconstruct its source from the launcher and commit chronology.
CORRECTION_SOURCE={
    "three-hour-correction-eval-earth":"8436a315f69e4800ac5c23310f8be4fa7636a8fa",
    "three-hour-correction-eval-switch":"8436a315f69e4800ac5c23310f8be4fa7636a8fa",
    "three-hour-correction-eval-launch":"df9ac2eb031cec71ede3257ad638b946a05be883",
}


def publish(raw,out,studies,workers):
    result={}
    for study,fit,ev,_ in studies:
        training,scoring=raw/fit,raw/ev
        if not (training/"complete.json").is_file():
            continue
        reg=training/"registration.json"
        entry=dict(training=dict(namespace=fit,registration_sha256=sha(reg),code=read(reg)["code"],
                                 complete_sha256=sha(training/"complete.json")))
        if study in ("B","A","Leap"):
            prior=ARCHIVE/("full-biped-gae-v1" if study=="B" else f"earth-extension-{study.lower()}-v1")/"registration.json"
            entry["prior_training"]=dict(registration_sha256=sha(prior),code=read(prior)["code"])
        if (scoring/"complete.json").is_file():
            evreg=scoring/"registration.json"
            code=read(evreg).get("code")
            files={p.name:sha(p) for p in sorted(scoring.glob("*.json"))}
            policies={}
            for file in ("independent.json","validation.json","history-continuation.json"):
                if file not in files:
                    continue
                for v in read(scoring/file):
                    i=v.get("item",v)
                    digest=i.get("sha256",i.get("checkpoint"))
                    policies.setdefault((i["name"],i["age"]),digest)
                    assert policies[i["name"],i["age"]]==digest
            entry["evaluation"]=dict(namespace=ev,code=code or CORRECTION_SOURCE.get(ev),
                revision_source="recorded in registration" if code else "reconstructed scorer source revision",
                raw_sha256=files,checkpoints=[dict(name=n,age=a,sha256=h)
                     for (n,a),h in sorted(policies.items(),key=lambda v:(v[0][0],v[0][1] or 0))])
        if study in ("Earth correction","Launch-only correction"):
            cal=raw/"three-hour-correction-earth/calibration.json"
            work,slip=read(cal)["scales"]
            entry["calibration"]=dict(sha256=sha(cal),positive_work=work,loaded_slip=slip,
                coefficients_used_in_reward=(study=="Earth correction"),
                details="Only the Earth economy arm applies the calibrated coefficients.")
        runs={}
        for row in workers:
            if row["study"]!=study:
                continue
            run=training/row["career"]
            age=row["last_age"]
            receipt=run/"resume-validation.json"
            replay=None
            if receipt.is_file():
                replay=read(receipt)
                assert replay["exact"]
                replay=dict(**replay,receipt_sha256=sha(receipt),
                    verification=("update 1152 to 1280; exact policy tensors and deterministic logged metrics"
                    if study=="B" else "exact policy, Adam, Torch/NumPy RNG, and exposure at prior boundary"))
            identity=("config.json" if study=="B" else "origin.json")
            folder=run/f"age-{age:03}"
            weights=run/f"{age}.pt" if study=="B" else folder/"policy.pt"
            recovery=run/f"{age}-recovery.pt" if study=="B" else folder/"resume.pt"
            assert sha(weights)==row["policy"] and sha(recovery)==row["recovery"]
            local=[run/"done.json",run/identity,run/"progress.csv",run/"validation.csv"]
            if study!="B":
                local.extend(run.glob("age-*/updates.json"))
                local.extend(run.glob("age-*/complete.json"))
            else:
                local.extend(run.glob("*-recovery.json"))
            runs[row["career"]]=dict(last_age=age,policy_sha256=row["policy"],
                exact_replay=replay,last_recovery=dict(sha256=row["recovery"],status="saved; restart not verified"),
                raw_sha256={str(p.relative_to(run)):sha(p) for p in sorted(local) if p.is_file()})
        entry["careers"]=runs
        result[study]=entry
    save(out/"provenance.json",result)
