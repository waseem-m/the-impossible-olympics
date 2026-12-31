"""Read-only evidence checks. No production Board constructor or permission setters."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

LOCAL = "rl-correction-local"
VERSION = "scientific-correction-v2"
SECTIONS = {
    "G1": "core/physics core/races core/critics",
    "G2": "release/unit-journal core/pilot core/ancestry",
    "G3": "release/unit-integrity release/unit-repairs412",
    "G4": ("release/unit-native412 release/unit-seal412 release/unit-graph "
           "release/unit-integration release/unit-pipeline"),
    "G5": "release/unit-bind412 release/unit-admission release/unit-slots release/unit-guard",
    "G6": "proof/chain-negative",
    "G7": "proof/chain-positive",
}


class Hold(Exception):
    """An incomplete or unverifiable dependency. No claim and no retry charge."""


def require(ok, why):
    if not ok:
        raise Hold(why)


def data(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, content):
    """Replace a private, derived file only after a complete write."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(content, bytes):
        content = encode(content)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.3)


def _binding(local):
    with closing(readonly(local / "work.sqlite")) as db:
        return db.execute("SELECT build,science FROM r41_arm CROSS JOIN r41_permit "
                          "WHERE r41_arm.k=1 AND r41_permit.k=1").fetchone()


def _checks(local, home, cfg, doc):
    """Cross-check signed gate results against worker receipts and the current build."""
    require(set(doc["results"]) == set(SECTIONS), "Incomplete gate coverage")
    with closing(readonly(local / "work.sqlite")) as db:
        for gate, required in SECTIONS.items():
            results = doc["results"][gate]
            require(set(results) == set(required.split()), "Wrong checks in " + gate)
            for key, recorded in results.items():
                section, name = key.split("/")
                job = ("audit41/" + key if section == "proof" and key not in cfg["tasks"]
                       else f"audit41/{cfg['tasks'][key]}/{name}")
                record = db.execute("SELECT status,token,receipt FROM task WHERE id=?", (job,)).fetchone()
                require(record and record[0] == "done" and record[2] == recorded, job)
                file = local / "receipts" / (hashlib.sha256(job.encode()).hexdigest() + ".json")
                raw = file.read_bytes()
                require(hashlib.sha256(raw).hexdigest() == recorded, "Gate receipt changed")
                saved = json.loads(raw)
                result = saved["result"]
                require((saved["task"], saved["token"], result["name"], result["semantics"],
                         result["writer"]) == (job, record[1], name, cfg["semantics"], cfg["writer"]),
                        "Wrong verification owner or revision")
                require((saved["source_manifest"], saved["source_head"]) ==
                        (result["launch"], result["head"]), "Launch mismatch")
                build = home / "builds" / (result["launch"] + ".json")
                require(sha(build) == result["launch"], "Launch manifest changed")
                launched = data(build)
                needed = {"correction/"+f+".py" for f in
                          ("checks","worker","release","guard","provenance")}
                if name.startswith("unit-"):
                    needed.add("correction/test_"+name[5:]+".py")
                if section=="proof":
                    needed.update("correction/"+f+".py" for f in
                                  ("chain","studies","evidence","stats412","presentation"))
                require(launched["head"] == result["head"] and needed <= set(result["dependencies"]) and
                        all(launched["files"][k] == cfg["files"][k] for k in result["dependencies"]),
                        "Gate covers a different implementation")
                outcome = result["result"]
                if name=="pilot":
                    require(set(outcome["pairs"])=={"64","128","256"} and
                            len({digest(v["rollout"]) for v in outcome["pairs"].values()})==1, "Pilot parity")
                elif name=="ancestry":
                    require(outcome["motor"]=="identical" and len(outcome["paired"])==4, "Ancestry parity")
                elif section!="proof":
                    require(len(outcome["ids"])==outcome["count"]>0 and
                            len(outcome["skipped"])==outcome["skips"], "Incomplete test log")
                    if name.startswith("unit-"):
                        require(not outcome["skips"] and all(
                            k.startswith("correction.test_"+name[5:]+".") for k in outcome["ids"]), "Test mismatch")
                    for k,h in outcome.get("tests",{}).items():
                        require(sha(Path(cfg["path"])/(k.replace(".","/")+".py"))==h, "Test changed")
                if section == "proof":
                    require(outcome["interrupted"].startswith("confirm/"), "Recovery missing")
                    route = name.split("-")[1]
                    stages = result["result"]["verified"]
                    require(set(stages) == {"Final", "I", "II", "III"} and
                            result["result"]["route"] == route, "Incomplete integration proof")
                    for stage, expected in stages.items():
                        folder = home / ("pipeline-" + route) / "studies" / stage
                        complete = folder / "complete.json"
                        require(sha(complete) == expected and
                                sha(folder / "verdict.json") == data(complete)["verdict"],
                                "Integration evidence changed")


def science(workspace, *, now=None, full=True):
    """Read permissions, never create, advance or refresh them."""
    local = workspace / LOCAL
    home = local / "r41"
    try:
        before = _binding(local)
        require(before and all(before), "Independent scoring held by G1–G7")
        current = data(home / "status41.json")
        age = (time.time() if now is None else now) - current["at"]
        require(0 <= age < 600 and not current.get("failure") and
                not current.get("disarmed") and current.get("science") == before[1],
                "Stale or inconsistent verification status")
        manifest = home / "active.json"
        require(sha(manifest) == before[0], "Unarmed build")
        cfg = data(manifest)
        doc = data(home / "science.json")
        code = digest([before[0], doc["results"]])
        require(cfg["all"] and doc["build"] == before[0] and
                code == before[1] == doc["permit"], "Permission mismatch")
        for name, key in (("protocol", "protocol"), ("gates", "prior_gates"), ("lineage", "lineage")):
            require(sha(local / VERSION / (name + ".json")) == cfg[key], "Registration changed")
        _checks(local, home, cfg, doc)
        if full:
            base = Path(cfg["path"])
            require(base.resolve().parents[1] == workspace.resolve(), "Unexpected source root")
            for name, fingerprint in cfg["files"].items():
                require(sha(base / name) == fingerprint, "Pinned file changed")
        require(_binding(local) == before and sha(manifest) == before[0], "Permission revoked")
        return before
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise Hold("Evidence unavailable or invalid") from exc


def local_output(workspace):
    root = workspace.resolve() / "rl-presentation-local"
    require(not root.is_symlink(), "Unsafe output path")
    root.mkdir(mode=0o700, exist_ok=True)
    for child in ("supplement", "snapshots", "review"):
        require(not (root / child).is_symlink(), "Unsafe output path")
    return root
