"""One read-only pass over the terminal generic HPO evidence in an accounted slot.

The caller has already fenced admissions and reconciled the last workers.
Large files remain in place. This module never admits, restores or trains a job.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

from . import recovery
from .safety import Hold, atomic, data, digest, encode, require, sha

# Private data, paths and training records stay outside Git. These digests bind
# the original registration and amendments, including the historical deadline.
PROVENANCE = ("registration", "wide-recovery", "report-recovery",
              "deadline-extension", "storage-reserve")
PROVENANCE_SHA = "2bb834698a2c13b41f8d78a9e400f2b5035ad41a15cd20533015d49d216b5677"
# 8 validated December 24–25 development receipts predate the handover and
# lack collect() log entries. Bind *exactly* those request/receipt hashes.
LOG_PREFIX = 717492
LOG_SHA = "26b0542f05a14c37792d90650030934b488739763f6aaccf51f6518327ba7c5d"
HISTORICAL_GAPS = "53eb08952612cd55c39b495c0bce1a3ce814871c3e5bc2a781d3c742682b6170"
CLEANUP = Path("storage-cleanup-20261225/deleted.jsonl")
CLEANUP_SHA = "ddef91563b01e6afe61ff3b49086c89ed7f091c85889edc1a3316aa767c23ca8"


def _guard(permit):
    """Check at most a second apart while making progress, and at each commit."""
    due = 0.

    def check(*, force=False):
        nonlocal due
        now = time.monotonic()
        if force or now >= due:
            require(permit(), "Retirement audit lease revoked")
            due = now + 1.

    return check


def _hash(path, check):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            check()
            block = f.read(4 << 20)
            if not block:
                return h.hexdigest()
            h.update(block)


def _publish(path, content, check):
    """Publish a private Linux copy exactly once, allowing identical retries."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
        check(force=True)
        try:
            os.link(stream.name, path)
        except FileExistsError:
            pass
        require(not path.is_symlink() and path.is_file() and path.read_bytes() == content,
                "Conflicting retirement archive: " + path.name)


def _stat(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _inventory(root, check):
    """Reject path redirection or changes during the final scan."""
    check(force=True)
    paths = list(root.glob("*.json"))
    for folder in ("runs", "requests", "athletes", "confirmed", "invalid"):
        group = root / folder
        require(not group.is_symlink(), "Redirected campaign directory")
        for path in group.rglob("*"):
            check()
            require(not path.is_symlink(), "Redirected job evidence")
            if not path.is_dir():
                paths.append(path)
    files = {}
    for path in paths:
        check()
        require(path.is_file() and not path.is_symlink() and
                path.suffix in (".pt", ".json", ".jsonl"), "Unresolved artifact " + str(path))
        if path.suffix == ".pt":
            require(path.with_suffix(".json").is_file(), "Missing checkpoint sidecar")
        files[path] = _stat(path)
    return files


def _check_cleanup(workspace, root, careers, files, check):
    """A missing older rolling file must have an actual deletion receipt."""
    path = workspace / CLEANUP
    require(_hash(path, check) == CLEANUP_SHA, "Changed cleanup history")
    retired = {}
    for line in path.read_bytes().splitlines():
        check()
        item = json.loads(line)
        if item["category"] == "superseded HPO rolling recovery":
            retired[Path(item["path"])] = item
    for key, run in careers.items():
        check()
        for side in run["retired_sidecars"]:
            meta = root / "runs" / key / side
            record = retired.get(meta.with_suffix(".pt").resolve())
            receipt = data(meta)
            require(record and record["ident"] == key and record["age"] == receipt["age"]
                    and record["sha256"] == receipt["sha"], "Undocumented rolling deletion " + key)
            kept = root / "runs" / key / f"state-{record['retained_age']}.pt"
            require(str(kept.resolve()) == record["retained"] and
                    files[kept] == record["retained_sha"], "Missing retained anchor " + key)


def _log_checks(log, root, files, careers, targets, receipts, check):
    require(log.endswith(b"\n") and hashlib.sha256(log[:LOG_PREFIX]).hexdigest() == LOG_SHA,
            "Incomplete or changed historical worker ledger")
    scores = Counter()
    fits = set()
    failures = Counter()
    for line in log.splitlines():
        check()
        row = json.loads(line)
        task = row["task"]
        require(row["seconds"] >= 0 and row["at"], "Incomplete worker exit")
        if row["exit"]:
            failures[task] += 1
        elif task.startswith("fit-"):
            name, end = task[4:].rsplit("-", 1)
            require(name in careers and int(end) in targets[name], "Unregistered fit " + task)
            fits.add(name)
        else:
            scores[task] += 1
    require(fits == careers.keys(), "Career missing from successful worker log")
    require(all(n == 1 for n in scores.values()) and scores.keys() <= receipts.keys(),
            "Duplicate exit or missing evaluation receipt")
    gaps = {key: [files[root / "requests" / (key + ".json")], receipts[key]]
            for key in receipts.keys() - scores.keys()}
    require(digest(gaps) == HISTORICAL_GAPS, "Unexpected evaluation log gap")
    return dict(unlogged_historical_receipts=sorted(gaps), failed_attempts=dict(failures))


def _audit(workspace, out_dir, permit):
    check = _guard(permit)
    check(force=True)
    root = workspace / recovery.BASE
    ledger = workspace / recovery.LOG
    require(not ledger.is_symlink() and not out_dir.is_symlink() and
            not out_dir.resolve().is_relative_to(root.resolve()), "Unsafe retirement path")
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    initial = _inventory(root, check)
    files = {}
    started = last = time.monotonic()
    checked = 0

    def progress():
        nonlocal last
        check()
        if time.monotonic() - last >= 10:
            atomic(out_dir / "audit-progress.json", dict(at=time.time(), checked=checked,
                   total=len(initial), elapsed=time.monotonic()-started))
            last = time.monotonic()

    log = ledger.read_bytes()
    queue = data(root / "queue.json")
    reg = data(root / "registration.json")
    provenance = {name: sha(root / (name + ".json")) for name in PROVENANCE}
    require(digest(provenance) == PROVENANCE_SHA, "Generic registration or amendment changed")
    jobs, targets = recovery._catalog(reg, queue)
    runs = {p.name: p for p in (root / "runs").iterdir() if p.is_dir()}
    require(runs.keys() <= jobs.keys(), "Unregistered training careers")
    for path in sorted(initial):
        files[path] = _hash(path, check)
        checked += 1
        progress()
    careers = {}
    for name, path in sorted(runs.items()):
        check()
        careers[name] = recovery._run(path, jobs[name], targets[name], files)
        progress()
    _check_cleanup(workspace, root, careers, files, check)
    for item in queue["nominations"].values():
        check()
        require(item["run"] in careers, "Missing nominated career")
    receipts = {}
    for path in files:
        check()
        if path.parent.parent.name in ("runs", "athletes") and path.name.startswith(
                ("dev-", "validation-", "independent-", "stress-")):
            key = recovery._receipt(root, path, reg, files)
            require(key not in receipts, "Duplicate receipt " + key)
            receipts[key] = files[path]
            progress()
    status = _log_checks(log, root, files, careers, targets, receipts, check)
    require(log == ledger.read_bytes() and initial == _inventory(root, check),
            "Generic evidence changed during retirement")
    log_sha = hashlib.sha256(log).hexdigest()
    queue_sha = files[root / "queue.json"]
    summary = dict(schema="generic-retirement-v1", log_sha=log_sha, log_bytes=len(log),
                   queue_sha=queue_sha, registration_sha=provenance["registration"],
                   careers=len(careers), receipts=len(receipts), artifacts=len(files),
                   bytes=sum(s[2] for s in initial.values()), **status)
    manifest = dict(summary=summary, provenance=provenance, cleanup_sha=CLEANUP_SHA,
                    careers=careers, receipts=receipts,
                    artifacts={str(p.relative_to(root)): h for p, h in files.items()})
    for filename in ("queue.json", "registration.json"):
        raw = (root / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == files[root / filename], "Changed " + filename)
        _publish(out_dir / filename, raw, check)
    _publish(out_dir / ledger.name, log, check)
    _publish(out_dir / "manifest.json", encode(manifest), check)
    _sync(out_dir)
    return dict(summary, manifest_sha=digest(manifest))


def _sync(out_dir):
    fd = os.open(out_dir, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_proof(path, result, *, permit):
    # Recheck after flushing the temporary bytes, immediately before the link.
    _publish(path, encode(result), _guard(permit))
    _sync(path.parent)


def audit(workspace, out_dir, *, permit):
    """Run only under accounted ownership after drain. Never authorize execution."""
    try:
        return _audit(Path(workspace), Path(out_dir), permit)
    except (OSError, KeyError, TypeError, ValueError, IndexError, zipfile.BadZipFile) as exc:
        raise Hold(f"Incomplete generic evidence: {exc}") from exc
