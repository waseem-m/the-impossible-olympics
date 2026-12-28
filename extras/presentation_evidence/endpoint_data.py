"""Read only Final endpoint evidence. The corrected engine is imported only in a leased worker."""
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re

from . import scoring
from .safety import LOCAL, VERSION as CORRECTED, data, digest, encode, readonly, require, sha

VERSION = "final-endpoint-diagnostic-v1"
AGE = 12_582_912
SEEDS = (209101, 209102, 209103)
CONFIGS = tuple(f"{arm}-speed{bonus}-gae0.995-kl0"
                for arm in ("Fast-B", "Fast-C", "Living2-B", "Living2-C", "Mix2-B", "Mix2-C")
                for bonus in ([0.1, 0.25, 0.5] if arm == "Fast-B" else [0.1]))
ENDPOINTS = tuple(f"{config}-{s}-{AGE}" for config in CONFIGS for s in SEEDS)
TIERS = ["nominal"]*32 + ["ordinary"]*96 + ["hard"]*48
FIRST = 1744101000
FIELDS = ("key", "tier", "repeats", "distance", "dt", "layout", "start", "physics")
ORIGINAL = "rl-final/extras/results/artifacts/final-robustness-v1"
ADAPTER = "academy-rear-edge-v1"
# The older packets had no .proof files. These digests freeze the archived bytes as
# observed before scoring. Only the original implementation may exhibit this exact
# stop/command discrepancy. Keep its adjudicated fall and do not repair its data.
ARCHIVE = "d9039cfc207957d6c32c908739d8aba7256f7fca4b1ba18ea5e2e8d3fb1250a6"
OVERRUN = dict(id="Mix2-C-speed0.1-gae0.995-kl0-209102-12582912", distance=48,
                key=1744101110, commands=1481, elapsed=8.914, failure="fall",
                row_sha="de53b3575a8c979c6149e062bc2c05b886ac4e7798ef48a3d061b27686ed459b")


def _panel(distance):
    require(distance in (24,48), "Unexpected race distance")
    return [dict(key=FIRST+i,tier=tier,repeats=distance//24) for i,tier in enumerate(TIERS)]


def validate(row, scenario, *, _original=None):
    """Validate adjudicated Biped rows, including the actual 2 ms stop tick."""
    require(digest({k:row[k] for k in FIELDS})==digest(scenario), "Unmatched physical scenario")
    d,t = row["distance"], row["elapsed"]
    ticks = round(t/.002)
    require(row["dt"]==.002 and 0<t<=d/2 and t==ticks*.002
            and type(row["commands"]) is int and type(row["prefix"]) is int
            and 0<=row["prefix"]<=d//8 and type(row["finish"]) is bool
            and all(math.isfinite(row[x]) for x in ("peak","metres")), "Invalid race counters")
    if row["commands"]!=(ticks+3)//4:
        require(_original==OVERRUN["id"] and digest(row)==OVERRUN["row_sha"],
                "Unexplained command overrun")
    if row["finish"]:
        require(row["failure"] is None and row["time"]==t and row["prefix"]==d//8
                and row["metres"]>=d, "Illegal completion")
    else:
        reason=row["failure"]
        require(row["time"] is None and reason in ("contact","fall","missed_clearance",
                "progressing_timeout","stalled_timeout") and (not reason.endswith("timeout") or t==d/2),
                "Invalid failure")


def _identity(rec, semantics=None):
    prefix=[ADAPTER] if semantics is None else [CORRECTED,semantics]
    return digest(prefix+[rec["checksum"],rec["schema"],rec["view"],rec["activation"],
                          rec["recipe"],bool(rec["residual"]),bool(rec["weights"])])


def _receipt(db, local, key, active):
    token,expected=db.execute("SELECT token,receipt FROM task WHERE id=? AND status='done'",(key,)).fetchone()
    path=local/"receipts"/(hashlib.sha256(key.encode()).hexdigest()+".json")
    packet=data(path)
    rev=packet["source_manifest"]
    require(re.fullmatch("[0-9a-f]{64}",rev), "Malformed build identity")
    src=local/"r41/builds"/(rev+".json")
    producer=data(src)
    require(sha(path)==expected and packet["task"]==key and packet["token"]==token
            and sha(src)==rev and packet["source_head"]==producer["head"]
            and all(producer[k]==active[k] for k in ("protocol","lineage","semantics","writer")),
            "Unbound corrected task "+key)
    return expected,packet["result"]


def _career(root, ident, record, job):
    config,seed,_=ident.rsplit("-",2)
    parent,arm,bonus,_,_=config.split("-")
    folder=root/"training"/config/seed
    weight=folder/f"policy-{AGE}.pt"
    side=weight.with_suffix(".json")
    bill=folder/f"cost-{AGE}.json"
    info,cost=data(side),data(bill)
    require(record["experiment"]==config and record["arm"]==arm==job["arm"]
            and job["bonus"]==float(bonus[5:]) and job["kl"]==record["kl"]==0
            and job["cfg"]["lam"]==.995 and record["base_id"]==parent and record["body"]=="biped"
            and record["seed"]==job["seed"]==cost["seed"]==int(seed)
            and job["cfg"]["activation"]==record["activation"] and not record["residual"]
            and record["parent"]==job["parent"] and data(folder/"job.json")==job
            and record["age"]==info["age"]==info["commands"]==cost["age"]==AGE
            and Path(record["weights"])==weight and not weight.is_symlink()
            and record["checksum"]==info["sha"]==cost["policy_sha"]==sha(weight),
            "Unmatched endpoint "+ident)
    return dict(record=record,job=sha(folder/"job.json"),metadata=sha(side),
                cost=sha(bill),validation={})


def _path(workspace, ident, distance, label):
    require(label in ("A","C") and ident in ENDPOINTS and distance in (24,48), "Invalid endpoint request")
    root=workspace/ORIGINAL if label=="A" else workspace/LOCAL/CORRECTED/"common"
    return root/"races/validation"/str(distance//24)/(ident+".json")


def reference(workspace, spec, ident, distance, label):
    """Re-read independently authenticated rows, never taking either source as B."""
    path=_path(workspace,ident,distance,label)
    src=spec["participants"][ident][label]
    raw=path.read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    require(h==src["validation"][str(distance)], "Changed "+label+" packet")
    packet=json.loads(raw)
    rec=src["record"]
    rows=packet["rows"]
    require(packet["checkpoint"]==rec["checksum"] and packet["identity"]==src["identity"]
            and packet["id"]==ident and packet["adapter"]==(ADAPTER if label=="A" else CORRECTED)
            and packet["source"] is None and packet["source_sha"] is None, "Foreign evaluation")
    if label=="C":
        require(packet["semantics"]==spec["semantics"] and packet["row_hash"]==digest(rows)
                and packet["panel"]==digest(_panel(distance)) and data(path.with_suffix(".proof"))["sha"]==h,
                "Unverified corrected validation")
    for row,case in zip(rows,spec["scenarios"][str(distance)],strict=True):
        validate(row,case,_original=ident if label=="A" else None)
    return rows


def _scenarios(original):
    cases={}
    for d in (24,48):
        rows=data(original/"races/validation"/str(d//24)/(ENDPOINTS[0]+".json"))["rows"]
        for row,q in zip(rows,_panel(d),strict=True):
            require(all(row[k]==v for k,v in q.items()) and row["distance"]==d
                    and len(row["layout"])==d//8 and all(re.fullmatch("[0-9a-f]{64}",row[k])
                    for k in ("physics","start")), "Invalid historical panel")
        cases[str(d)]=[{k:r[k] for k in FIELDS} for r in rows]
    return cases


def build(workspace):
    """Deterministic read-only registration. No simulator, training or test-set access."""
    local=workspace/LOCAL
    old=workspace/ORIGINAL
    new=local/CORRECTED
    common=new/"common"
    live=local/"r41/active.json"
    active=data(live)
    protocol=data(new/"protocol.json")
    require(active["semantics"]==scoring.EXECUTION and sha(new/"protocol.json")==active["protocol"]
            and sha(new/"lineage.json")==active["lineage"]==protocol["lineage"],
            "Changed registered implementation")
    scoring.simulator_binding(workspace,protocol["semantics"],active)
    original=data(old/"protocol.json")
    catalog=data(old/"shortlist.json")["records"]
    locked=data(old/"training-lock.json")["ids"]
    careers=data(new/"lineage.json")["final"]
    require(original["adapter"]==ADAPTER and tuple(original["seeds"])==SEEDS
            and sorted(i for i in locked if i.endswith("-"+str(AGE)))==sorted(ENDPOINTS)
            and len(careers)==24, "Original endpoint inventory")
    spec=dict(version=VERSION,age=AGE,semantics=active["semantics"],build=sha(live),
              corrected_revision=active["head"],protocol=active["protocol"],lineage=active["lineage"],
              original_revision=original["revision"],original_adapter=ADAPTER,
              original_files={f:sha(old/f) for f in ("protocol.json","training-lock.json","shortlist.json")},
              original_packets=ARCHIVE,historical_overrun=OVERRUN,
              participants={},scenarios=_scenarios(old))
    archived={}
    with closing(readonly(local/"work.sqlite")) as db:
        for ident in ENDPOINTS:
            config,seed,_=ident.rsplit("-",2)
            parent=config.split("-")[0]
            lineage=careers[config+"/"+seed]
            job=lineage["job"]
            a=_career(old,ident,catalog[ident],job)
            c=_career(common,ident,data(common/"records"/(ident+".json")),
                      dict(job,parent=data(common/"records"/(parent+".json"))))
            require(a["job"]==lineage["sha"] and job["parent"]==catalog[parent], "Parent ancestry")
            a["identity"]=_identity(a["record"])
            c["identity"]=_identity(c["record"],spec["semantics"])
            c["fit"],fit=_receipt(db,local,f"fit/{config}/{seed}/{AGE}",active)
            c["measure"],measure=_receipt(db,local,"measure/"+ident,active)
            require(fit["actor"]==c["record"]["checksum"] and fit["spec"]==c["job"]
                    and fit["age"]==AGE and fit["id"]==ident and fit["owner"]=="Final",
                    "Wrong corrected training receipt")
            spec["participants"][ident]=dict(config=config,seed=int(seed),A=a,C=c,
                                             B_identity=_identity(a["record"],spec["semantics"]))
            for d in (24,48):
                archived[f"{ident}/{d//24}"]=a["validation"][str(d)]=sha(_path(workspace,ident,d,"A"))
                c["validation"][str(d)]=measure["validation"][d//24-1]
                for label in ("A","C"):
                    reference(workspace,spec,ident,d,label)
    require(digest(archived)==ARCHIVE and len({p[l]["record"]["checksum"]
            for p in spec["participants"].values() for l in ("A","C")})==48, "Changed endpoint corpus")
    return spec


def _engine(workspace,spec):
    """Require the active launcher's exact modules and registered runtime, never v1 imports."""
    from correction import provenance
    from finish_line import data as final
    from fixed_race import sim, lengths, distill_hpo
    path=workspace/LOCAL/"r41/active.json"
    active=data(path)
    base=Path(active["path"])
    require(__debug__ and sha(path)==spec["build"] and active["protocol"]==spec["protocol"]
            and active["semantics"]==spec["semantics"]==provenance.semantics()
            and active["writer"]==provenance.writer() and sim.NATIVE_CAP["hurdles","biped"]==12,
            "Incorrect corrected runtime")
    for module in (provenance,final,sim,lengths,distill_hpo):
        source=Path(module.__file__).resolve()
        require(source.parents[1]==base and sha(source)==active["files"][str(source.relative_to(base))],
                "Unregistered judge source")
    protocol=data(workspace/LOCAL/CORRECTED/"protocol.json")
    require(sha(workspace/LOCAL/CORRECTED/"protocol.json")==spec["protocol"],"Protocol changed")
    provenance.registration(protocol)
    return final,sim


def judge(workspace,spec,ident,distance,label="A"):
    """B loads the original weights. C is for registered deterministic smoke checks only."""
    require(label in ("A","C") and ident in ENDPOINTS and distance in (24,48),
            "Wrong inference request")
    final,sim=_engine(workspace,spec)
    person=spec["participants"][ident]
    rec=person[label]["record"]
    expected=person["B_identity"] if label=="A" else person["C"]["identity"]
    require(final.identity(rec)==expected and sha(Path(rec["weights"]))==rec["checksum"],
            "Wrong inference identity")
    n=distance//24
    panel=final.panel("validation",n)
    require(panel==_panel(distance),"Validation cases changed")
    act=sim.load(rec)
    def race(scenario):
        i=scenario["key"]-FIRST
        require(0<=i<len(panel) and scenario==spec["scenarios"][str(distance)][i],
                "Outside registered panel")
        q=panel[i]
        bars=final.layout(q)
        require(digest(bars)==digest(scenario["layout"]), "Regenerated layout changed")
        result=sim.jump(rec,act,q["key"],bars,12*n,line=distance,native_sensors=True)
        row=json.loads(encode({**result,**q}))
        validate(row,scenario)
        return row
    return race
