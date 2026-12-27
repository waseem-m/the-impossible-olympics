"""Local queue and immutable content-addressed replay bundles. Never write to research archives."""

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[2]
LOCAL = Path(os.getenv("POP_LOCAL", HOME / "rl-population-local"))
BULK = Path(os.getenv("POP_BULK", "/mnt/shared/Project_in_RL/rl-population/replays-v1"))
ENGINE = Path(os.getenv("POP_ENGINE", HOME / "rl-matrix/extras"))
FX = HOME / "rl-fixed-distance/extras/results/artifacts/fixed-distance-v2"
FINAL = HOME / "rl-final/extras/results/artifacts/final-robustness-v1"
II = HOME / "rl-depth/extras/results/artifacts/critic-depth-v1"
III = HOME / "rl-matrix/extras/results/artifacts/critic-matrix-v1"
GIB = 1 << 30


def safe():
    return (
        Path("/mnt/shared").is_mount()
        and BULK.resolve().is_relative_to("/mnt/shared")
        and shutil.disk_usage("/mnt/shared").free > 25 * GIB
        and shutil.disk_usage("/").free > 21 * GIB
    )


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def atomic(path, blob):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(blob)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


@contextlib.contextmanager
def db():
    with contextlib.closing(sqlite3.connect(LOCAL / "board.sqlite", timeout=15)) as con:
        con.row_factory = sqlite3.Row
        with con:
            yield con


def init():
    LOCAL.mkdir(exist_ok=True)
    with db() as con:
        con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs (
          id TEXT PRIMARY KEY, spec TEXT, priority INTEGER, status TEXT DEFAULT 'pending',
          tries INTEGER DEFAULT 0, started REAL, summary TEXT, error TEXT);
        CREATE INDEX IF NOT EXISTS todo ON jobs(status,priority);
        CREATE TABLE IF NOT EXISTS lists (id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS refs (name TEXT, job TEXT, PRIMARY KEY(name,job));
        CREATE INDEX IF NOT EXISTS uses ON refs(job);
        """)


def pack(job):
    return BULK / job[:2] / (job + ".json.gz")


def enqueue(con, name, spec, priority):
    sig = digest([1, spec["identity"], spec["course"]])
    con.execute(
        """INSERT INTO jobs(id,spec,priority) VALUES (?,?,?)
      ON CONFLICT(id) DO UPDATE SET priority=min(priority,excluded.priority)
      WHERE priority>excluded.priority""",
        (sig, dump(spec), priority),
    )
    con.execute("INSERT OR IGNORE INTO refs VALUES (?,?)", (name, sig))
    return sig


def claim(custom_only=False):
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute(
            """UPDATE jobs SET status=CASE WHEN tries>=3 THEN 'failed' ELSE 'pending' END,
                     error='interrupted worker' WHERE status='busy' AND started<?""",
            (time.time() - 300,),
        )
        row = con.execute(
            """SELECT * FROM jobs WHERE status='pending' AND
                        EXISTS (SELECT 1 FROM refs WHERE job=jobs.id AND (?=0 OR name LIKE 'custom-%'))
                        ORDER BY priority,rowid LIMIT 1""",
            (int(custom_only),),
        ).fetchone()
        if row:
            con.execute(
                "UPDATE jobs SET status='busy',tries=tries+1,started=? WHERE id=?",
                (time.time(), row["id"]),
            )
        return row


def commit(key, data, elapsed):
    blob = gzip.compress(dump(data).encode(), compresslevel=3, mtime=0)
    atomic(pack(key), blob)
    summary = {k: v for k, v in data.items() if k != "samples"}
    summary.update(wall=round(elapsed, 4), sha=hashlib.sha256(blob).hexdigest())
    with db() as con:
        con.execute(
            "UPDATE jobs SET status='ready',summary=?,error=NULL WHERE id=?", (dump(summary), key)
        )


def fail(row, error):
    with db() as con:
        con.execute(
            "UPDATE jobs SET status=?,error=? WHERE id=?",
            ("failed" if row["tries"] >= 1 else "pending", error, row["id"]),
        )


def counts(con):
    return dict(
        con.execute("""SELECT status,count(*) FROM jobs
        WHERE EXISTS (SELECT 1 FROM refs WHERE job=jobs.id) GROUP BY status""")
    )
