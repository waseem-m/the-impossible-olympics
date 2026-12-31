"""Shared, offline checks for the course report's committed evidence."""

import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "submission/evidence"


def require(condition, message):
    """Keep integrity checks effective even under python -O."""
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def verify_files(root=ROOT):
    """Verify the public files only. Historical source lists describe external inputs."""
    base = root / "submission/evidence"
    seen = set()
    for line in (base / "records.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = root / relative
        require(
            path.resolve().is_relative_to(root) and path not in seen,
            f"Invalid or repeated evidence path {relative}",
        )
        seen.add(path)
        require(
            path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"Missing or changed evidence file {relative}",
        )
    require(seen and set(base.rglob("*.csv")) <= seen, "Incomplete public evidence manifest")
    return len(seen)


def verify_sources():
    """Cross-check the two packet digests and the on-Git part of the source index."""
    folder = ROOT / "extras/tier1/evidence/scores"
    digests = json.loads((folder / "digest.json").read_text())
    for study in ("cat-running", "cat-living"):
        data = (folder / f"{study}.json.gz").read_bytes()
        require(hashlib.sha256(data).hexdigest() == digests[study], f"Tier 1 digest for {study}")

    for row in read_rows(EVIDENCE / "supplement/sources.csv"):
        path = row["relative_path"]
        if path.startswith("project/"):
            file = ROOT / path.removeprefix("project/")
            require(
                file.resolve().is_relative_to(ROOT)
                and hashlib.sha256(file.read_bytes()).hexdigest() == row["sha256"],
                f"Changed V4.1 source {path}",
            )


def close(actual, expected, name):
    """Absolute tolerance for float round-off, independent of display precision."""
    require(
        isclose(actual, expected, rel_tol=0, abs_tol=1e-12), f"{name}: expected {expected}, got {actual}"
    )
