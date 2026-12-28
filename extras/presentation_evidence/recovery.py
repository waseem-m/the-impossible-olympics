"""Generic HPO pause evidence. No scheduling, queue changes or checkpoint writes.

After ownership reconciliation, collect() and its final queue persist, run
verify_exits(workspace, pre_drain_byte_offset, pre_drain_task_names). In a spare
accounted slot run snapshot(workspace) and bind its digest outside this module.
verify(workspace, manifest) re-reads every retained byte. No background scans.
arm() requires an externally approved *new* window. It returns a first-resume
reader for a future isolated runner. It cannot enable the historical dispatcher.
"""
from collections import Counter
import json
from pathlib import Path
import pickletools
import time
import zipfile

from .safety import Hold, data, digest, require, sha

BASE = Path("rl-hpo/extras/results/artifacts/deadline-ppo-hpo-v1")
LOG = Path("rl-hpo-local/worker-time.jsonl")
WINDOW_END = 1798698600  # 2026-12-31 08:30 Israel. Never extended here.
AFTER_PRESENTATION = 1798754400  # 2027-01-01 00:00 Israel
REVISION = "generic-freeze-v1"
REQUIRED = {"lanes", "physics", "policy", "optimizer", "random", "numpy", "torch",
            "obs", "starts", "age", "updates", "stats", "job_sha"}


def log_offset(workspace):
    return (workspace / LOG).stat().st_size


def verify_exits(workspace, starting_log_bytes, tasks):
    """Require one acknowledged clean exit per captured task and no arrivals."""
    expected = Counter(tasks)
    require(all(n == 1 for n in expected.values()), "Duplicate active task")
    with (workspace / LOG).open("rb") as stream:
        require(0 <= starting_log_bytes <= log_offset(workspace), "Exit log truncated")
        stream.seek(starting_log_bytes)
        seen = Counter()
        for line in stream:
            require(line.endswith(b"\n"), "Uncommitted exit record")
            row = json.loads(line)
            require(row["exit"] == 0 and row["seconds"] >= 0 and row["at"], "Unclean exit")
            seen[row["task"]] += 1
    require(expected == seen, "Missing, unexpected or repeated exits")
    return True


def _catalog(reg, queue):
    jobs = {}
    targets = {}
    blocks = {b["id"]: b for b in queue["blocks"]}
    require(len(blocks) == len(queue["blocks"]), "Duplicate queue block")
    for bid in queue["admitted"]:
        b = blocks[bid]
        family = b["family"]
        parent = {"switch": "Switch", "wide": "horizon/wide/1536"}.get(family)
        for method in b["methods"]:
            for cfg in b["recipes"].values():
                for seed in b["seeds"]:
                    name = f"{family}-{method}-{seed}-{digest(cfg)[:14]}"
                    job = dict(family=family, method=method, cfg=cfg, seed=seed,
                               parent=reg["parents"][parent] if parent else None)
                    require(jobs.setdefault(name, job) == job, "Job identity collision")
                    marks = targets.setdefault(name, set())
                    marks.add(b["end"])
                    marks.update(n for n in reg["windows"][family] if n <= b["end"])
    return jobs, targets


def _packet(path, age, identity):
    """Inspect torch.save metadata without importing torch or executing pickle."""
    with zipfile.ZipFile(path) as z:
        meta, = [s for s in z.namelist() if s.endswith("/data.pkl")]
        fields, pending, found = set(), None, {}
        with z.open(meta) as stream:
            for op, item, _ in pickletools.genops(stream):
                if op.name in ("MEMOIZE", "BINPUT", "LONG_BINPUT"):
                    continue
                if pending:
                    found[pending] = item
                    pending = None
                if isinstance(item, str) and item in REQUIRED:
                    fields.add(item)
                    if item in ("age", "job_sha", "updates"):
                        pending = item
    require(REQUIRED <= fields and found.get("age") == age and found.get("job_sha") == identity
            and found.get("updates", 0) > 0, "Incomplete or mismatched recovery " + path.name)
    return found["updates"]


def _run(path, job, targets, files):
    """A missing or damaged latest state never permits falling back to an older one."""
    identity = digest(job)
    require(data(path / "job.json") == job and data(path / "init.json")["actor"], path.name)
    progress = data(path / "progress.json")
    age = progress["age"]
    stride = job["cfg"]["steps"] * job["cfg"]["lanes"]
    require(0 < age <= max(targets) and age % stride == 0 and progress["increment"] > 0 and
            progress["increment"] + progress["started_age"] == age, "Invalid progress " + path.name)
    with (path / "updates.jsonl").open("rb") as stream:
        stream.seek(max(0, (path / "updates.jsonl").stat().st_size - 16384))
        end = stream.read()
        require(end.endswith(b"\n") and json.loads(end.splitlines()[-1])["age"] == age,
                "Progress journal divergence " + path.name)
    marks = {m for m in targets if m <= age}
    current, cleaned, saved, policies = [], [], set(), set()
    for prefix in ("policy-", "state-"):
        for side in sorted(path.glob(prefix + "*.json")):
            rec = data(side)
            step, weights = rec["age"], side.with_suffix(".pt")
            require(0 < step <= age and step % stride == 0, "Receipt age " + str(side))
            rolling = side.stem in ("state-rolling-0", "state-rolling-1")
            if rolling and not weights.exists() and step < age:
                cleaned.append(side.name)
                continue
            require(files[weights] == rec["sha"], "Checkpoint checksum " + str(weights))
            if not rolling:
                require(side.stem == f"{prefix}{step}", "Misnamed checkpoint")
            if prefix == "policy-":
                require(rec["commands"] == step, "Wrong policy command count")
                policies.add(step)
            else:
                if not rolling:
                    saved.add(step)
                if step == age:
                    current.append(weights)
    require(policies == marks == saved and len(current) == 1, "Checkpoint coverage " + path.name)
    source = current[0]
    require(source.stat().st_size == progress["packet_bytes"], "Recovery byte count")
    updates = _packet(source, age, identity)
    return dict(job_sha=identity, age=age, updates=updates, file=source.name, sha=files[source],
                milestones=sorted(marks), retired_sidecars=cleaned, target=max(targets))


def _receipt(root, path, reg, files):
    folder, stem = path.parent.name, path.stem
    split, suffix = stem.split("-", 1)
    if path.parent.parent.name == "runs":
        key = f"eval-{folder}-{stem}" if split == "dev" else f"confirm-{folder}-{suffix}"
    else:
        key = folder + "-" + stem.replace("validation-", "val-")
    req = data(root / "requests" / (key + ".json"))
    receipt = data(path)
    require(split == receipt["split"] == req["split"] and receipt["weights"] == req["sha"],
            "Receipt/request disagreement " + key)
    if req["weights"]:
        weights = Path(req["weights"])
        require(weights in files and weights.parent.parent == root / "runs", "Unowned weights")
        job = data(weights.parent / "job.json")
        require(files[weights] == req["sha"] and
                all(req[k] == job[k] for k in ("family", "cfg", "parent")), "Wrong actor " + key)
        if path.parent.parent.name == "runs":
            require(weights == path.parent / f"policy-{suffix}.pt", "Wrong evaluation age")
    else:
        require(req["parent"] in reg["parents"].values() and
                req["sha"] == req["parent"]["checksum"], "Unknown frozen comparator")
    if split in ("independent", "stress"):
        seal = Path(req["seal"])
        identity = {k: req[k] for k in ("family", "cfg", "parent", "weights", "sha")}
        require(seal in files and identity in data(seal)["participants"], "Missing seal " + key)
    runner = req["family"] in ("running", "switch")
    n = (12 if runner else 2) if split == "stress" else (6 if runner else 4)
    rows = receipt["rows"]
    require(Counter(row["key"] for row in rows) == Counter({k: n for k in reg["panels"][split]})
            and len({(row["case"], row["key"]) for row in rows}) == len(rows)
            and sum(row["commands"] for row in rows) == receipt["commands"], "Panel coverage " + key)
    return key


def _inventory(workspace):
    root = workspace / BASE
    log = workspace / LOG
    controls = [log, root / "queue.json", root / "registration.json"]
    before = [sha(p) for p in controls]
    reg, queue = data(controls[2]), data(controls[1])
    revision = None
    for name in ("wide-recovery", "report-recovery", "deadline-extension", "storage-reserve"):
        record = data(root / (name + ".json"))
        require(record["registration_sha"] == before[2] and
                (revision is None or record["previous_revision"] == revision), "Registration chain")
        revision = record["revision"]
        if name == "deadline-extension":
            require(record["cutoff"] == WINDOW_END, "Historical cutoff changed")
    jobs, targets = _catalog(reg, queue)
    runs = {d.name: d for d in (root / "runs").iterdir() if d.is_dir()}
    require(runs.keys() <= jobs.keys(), "Unregistered careers")
    paths = list(root.glob("*.json"))
    for group in ("runs", "requests", "athletes", "confirmed"):
        paths.extend(p for p in (root / group).rglob("*") if p.is_file())
    files = {}
    for path in sorted(paths):
        require(not path.is_symlink() and path.suffix in (".pt", ".jsonl", ".json"),
                "Unresolved artifact " + str(path))
        if path.suffix == ".pt":
            require(path.with_suffix(".json").is_file(), "Missing sidecar " + str(path))
        files[path] = sha(path)
    careers = {name: _run(path, jobs[name], targets[name], files) for name, path in runs.items()}
    for name, item in queue["nominations"].items():
        require(item["run"] in careers, "Missing nominated career " + name)
    receipts = {}
    for path in files:
        if path.parent.parent.name in ("runs", "athletes") and path.name.startswith(
                ("dev-", "validation-", "independent-", "stress-")):
            key = _receipt(root, path, reg, files)
            require(key not in receipts, "Duplicate receipt " + key)
            receipts[key] = files[path]
    completed = set()
    with log.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["exit"] != 0:
                continue
            task = row["task"]
            if task.startswith("fit-"):
                name, end = task[4:].rsplit("-", 1)
                require(name in careers and int(end) in targets[name], "Missing fit " + task)
            else:
                require(task in receipts, "Missing evaluation " + task)
                completed.add(task)
    require(completed == receipts.keys(), "Uncollected evaluation receipts")
    require(before == [sha(p) for p in controls], "Queue changed during inventory")
    return dict(schema=REVISION, revision=revision, log_sha=before[0], log_bytes=log.stat().st_size,
                queue_sha=before[1], registration_sha=before[2], historical_cutoff=WINDOW_END,
                careers=careers, unstarted=sorted(jobs.keys() - runs.keys()), receipts=receipts,
                files={str(p.relative_to(root)): v for p, v in files.items()})


def snapshot(workspace: Path) -> dict:
    """Read-only final inventory. Requires externally established ownership drain."""
    try:
        return _inventory(workspace)
    except (KeyError, TypeError, ValueError, OSError, IndexError, zipfile.BadZipFile) as error:
        raise Hold(f"Incomplete generic recovery evidence: {error}") from error


def verify(workspace, manifest):
    require(digest(snapshot(workspace)) == digest(manifest), "Generic inventory mismatch")
    return True


def strict_latest(path, entry):
    """First resume only. Never call hpo.fit.latest for a suspended career."""
    source = path / entry["file"]
    require(digest(data(path / "job.json")) == entry["job_sha"] and
            source.parent == path and sha(source) == entry["sha"] and
            data(source.with_suffix(".json")) == dict(age=entry["age"], sha=entry["sha"]) and
            data(path / "progress.json")["age"] == entry["age"] and
            _packet(source, entry["age"], entry["job_sha"]) == entry["updates"],
            "Strict restore rejected")
    return entry["age"], source


def arm(workspace, manifest, *, approved_digest, opens, closes):
    """Return a strict first-resume reader, never a permit to launch any job.

    The future runner must hold exclusive ownership, supply the separately
    authorized digest + window and persist subsequent progress in a new epoch.
    Unknown, unstarted and already advanced careers cannot use this reader.
    """
    def window():
        require(AFTER_PRESENTATION <= opens <= time.time() < closes, "Resume window closed")
    window()
    require(digest(manifest) == approved_digest, "Unapproved inventory")
    verify(workspace, manifest)
    root = workspace / BASE / "runs"

    def read(path):
        window()
        require(path.parent == root and path.name in manifest["careers"], "Unknown career")
        require(digest(manifest) == approved_digest, "Resume manifest changed")
        return strict_latest(path, manifest["careers"][path.name])
    return read
