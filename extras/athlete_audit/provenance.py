"""Build or verify the compact, repository-safe audit provenance manifest."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

from athlete_audit.benchmark import ROOT, TIER, read, sha

BASE = "c812f175a3d34113a4bb166fe411909ce070935c"
AUDIT_IMPL = "d88c18324900411b2103e0b5f9a76d2f3e8eb507"
AUDIT_RELEASE = "030306c632398c01f5565952ecf6a97fc1289797"


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def csv_bytes(header, rows):
    f = io.StringIO(newline="")
    w = csv.writer(f,lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return f.getvalue().encode()


def model_path(record):
    name = record["path"]
    checkout = TIER.parents[1]
    prefix = checkout.name+"/"
    # Registration was recorded in the original feature checkout. Rebuilding
    # in another checkout still resolves its tracked weights locally.
    if name.startswith("athlete-audit/"):
        return "checkout/"+name.removeprefix("athlete-audit/"), checkout/name.removeprefix("athlete-audit/")
    if name.startswith(prefix):
        return "checkout/"+name.removeprefix(prefix), checkout/name.removeprefix(prefix)
    return "workspace/"+name, ROOT/name


def manifests(audit, pilot, *, verify_weights=False):
    locked=read(audit/"registration.json")
    supplement=read(audit/"historical-supplement-registration.json")
    corrections=read(audit/"supplement-corrections/registration.json")
    confirm=read(audit/"confirmation.json")
    design=read(pilot/"design.json")
    records=[*locked["records"],*supplement["records"]]
    n=len(locked["records"])
    for idx,new in corrections.items():
        records[n+int(idx)]=new
    skipped={j+n for j in supplement["already_present"]}
    audited=[]
    cases=[]
    for i,r in enumerate(records):
        if i in skipped:
            continue
        logical, local=model_path(r)
        if verify_weights:
            assert sha(local)==r["checksum"],logical
        if i<n:
            repaired=audit/"screen-corrections"/f"{i:04}.json"
            first=f"screen-corrections/{i:04}.json" if repaired.is_file() else f"screen/{i:04}.json"
            registry="registration.json"
            reg_row=i
        else:
            reg_row=i-n
            corrected=str(reg_row) in corrections
            first=f"{'supplement-corrections' if corrected else 'supplement'}/{reg_row:04}.json"
            registry="supplement-corrections/registration.json" if corrected else "historical-supplement-registration.json"
        c=f"confirm/{i:04}.json" if i in confirm["entries"] else ""
        if c:
            assert canonical(r)==canonical(confirm["records"][i])
        assert "rows" in read(audit/first)
        if c:
            assert "rows" in read(audit/c)
        audited.append((i,r["name"],r["body"],r["schema"],r["view"],logical,r["checksum"],
                        sha256(canonical(r["recipe"])).hexdigest(),registry,reg_row,first,c))
        for f in sorted(pilot.glob(f"{i}-*.json")):
            x=read(f)
            assert x and all(q["id"]==i and q["actor"]==r["checksum"] for q in x)
            cases.append((i,x[0]["sport"],x[0]["event"],f.name,f.with_suffix(".npz").name,c,len(x)))

    artifacts=[]
    sums={}
    for series,root in (("audit",audit),("cat-pilot",pilot)):
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in (".json",".npz",".gz"):
                continue
            rel=p.relative_to(root).as_posix()
            digest=sha(p)
            sums[(series,rel)]=digest
            artifacts.append((series,rel,p.stat().st_size,digest))
    for ref,digest in design["existing_receipts"].items():
        assert digest==sums[("audit",ref)]
    assert len(audited)==1364 and len(confirm["entries"])==56
    assert sum(x[-1] for x in cases)==624 and len(cases)==52
    engine={}
    source={
        BASE:("extras/tier1/lane.py","extras/tier1/sprint.py","extras/tier1/obstacles.py",
              "extras/running.py","extras/sprint80/race.py","extras/live/actors.py",
              "extras/vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml"),
        AUDIT_IMPL:("extras/athlete_audit/benchmark.py","extras/athlete_audit/history.py"),
        AUDIT_RELEASE:("extras/athlete_audit/benchmark.py","extras/athlete_audit/report.py",
                       "extras/athlete_audit/recipes.py"),
        design["revision"]:("extras/athlete_audit/cat_falls.py",),
    }
    for rev,paths in source.items():
        engine[rev]={}
        for p in paths:
            content=subprocess.check_output(["git","show",f"{rev}:{p}"])
            engine[rev][p]=sha256(content).hexdigest()
    return {
      "checkpoint-map.csv":csv_bytes(
          ("id","checkpoint","body","schema","view","checkpoint_locator","checkpoint_sha256",
           "recipe_canonical_json_sha256","registry_path","registry_row","screen_receipt",
           "confirmation_receipt"),audited),
      "cat-pilot-map.csv":csv_bytes(
          ("id","sport","event","pilot_receipt","substep_signals","original_confirmation_receipt","races"),cases),
      "raw-checksums.csv":csv_bytes(("collection","relative_path","bytes","sha256"),artifacts),
      "code-revisions.json":json.dumps(dict(engine=engine,core_base=BASE,
          first_published_audit=AUDIT_IMPL,verified_audit_release=AUDIT_RELEASE,
          cat_pilot_execution=design["revision"]),indent=2,sort_keys=True).encode()+b"\n"
    }


def main(audit,pilot,output,verify):
    data=manifests(audit,pilot,verify_weights=verify)
    if verify:
        for name,expected in data.items():
            assert (output/name).read_bytes()==expected, name
        print("Verified compact manifest, all referenced actors and archived receipt hashes.")
    else:
        output.mkdir(exist_ok=False)
        for name,body in data.items():
            with (output/name).open("xb") as f:
                f.write(body)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit",type=Path)
    p.add_argument("pilot",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    main(a.audit,a.pilot,a.output,a.verify)
