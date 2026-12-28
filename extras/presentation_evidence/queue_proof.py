"""Proof of the two queue saves by the pinned, exclusively fenced Linux runner.

collect() and validation() each use tier1.common.safe_write *before* the
admission lock. Neither replacement has to change the JSON (or final inode).
A static snapshot alone can never certify this live handover.
"""
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

from .safety import Hold, digest, require

# linux/inotify.h. Observe the directory: a watch on the old file would
# disappear on the first replacement. No files are opened for writing.
_MODIFY, _ATTRIB, _CLOSE_WRITE = 2, 4, 8
_FROM, _TO, _CREATE, _DELETE = 64, 128, 256, 512
_LOST = 0x400 | 0x800 | 0x2000 | 0x4000 | 0x8000  # self-delete/move, unmount, overflow, ignored
_WATCH = (0x01000000 | 0x400 | 0x800 | _FROM | _TO | _CREATE | _DELETE
          | _MODIFY | _ATTRIB | _CLOSE_WRITE)  # IN_ONLYDIR and mutation events
_EVENT = struct.Struct("iIII")


def _read(path):
    """Read a complete regular file under one descriptor and check its binding."""
    with path.open("rb") as file:
        before = os.fstat(file.fileno())
        require(stat.S_ISREG(before.st_mode), "Non-regular queue evidence")
        raw = file.read()
        for after in (os.fstat(file.fileno()), path.lstat()):
            require(os.path.samestat(before, after) and before.st_size == after.st_size == len(raw)
                    and before.st_mtime_ns == after.st_mtime_ns and before.st_ctime_ns == after.st_ctime_ns,
                    "Unstable queue evidence")
    return json.loads(raw), hashlib.sha256(raw).hexdigest(), raw


def _snapshot(path):
    try:
        q, checksum, raw = _read(path)
        # The legacy writer uses this exact serialization. Also rejects duplicate
        # JSON keys, non-finite values, truncation and missing terminal newline.
        require(raw == (json.dumps(q, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
                "Incomplete or noncanonical queue")
        reg, registration, _ = _read(path.with_name("registration.json"))
        initial = reg["initial"] + reg["probes"]
        blocks = {b["id"]: b for b in q["blocks"]}
        admitted = q["admitted"]
        require(q["blocks"][:len(initial)] == initial and len(blocks) == len(q["blocks"])
                and isinstance(admitted, list) and len(set(admitted)) == len(admitted)
                and set(admitted) <= blocks.keys(), "Unregistered queue blocks")
        for b in blocks.values():
            require(b["end"] in reg["windows"][b["family"]] and b["methods"] and b["seeds"]
                    and b["recipes"]["base"] is not None, "Invalid block definition")
        require(isinstance(q["failed"], dict) and all(type(n) is int and n > 0 for n in q["failed"].values())
                and q["packages"] in ([], ["main"]) and isinstance(q["seals"], dict)
                and isinstance(q["stress_scheduled"], list) and q["last_followup"] in (None, "extension", "confirm")
                and isinstance(q["nominations"], dict), "Incomplete queue state")
        if "wide_recovery" in q or path.with_name("wide-recovery.json").exists():
            amendment, _, _ = _read(path.with_name("wide-recovery.json"))
            require(amendment["registration_sha"] == registration and q["wide_recovery"] == amendment["revision"],
                    "Queue registration mismatch")
        for key, n in q["nominations"].items():
            b = blocks[n["block"]]
            family = b["family"]
            track = "physics" if family in ("running", "switch") else "hurdles"
            cfg = b["recipes"][n["recipe"]]
            name = f"{family}-{n['method']}-{n['seed']}-{digest(cfg)[:14]}"
            require(key in (track+"-main", track+"-supplement") and b["id"] in admitted
                    and n["family"] == family and n["method"] in b["methods"] and n["seed"] in b["seeds"]
                    and n["run"] == name and n["passes"] is True and n["ages"] and
                    all(a <= b["end"] and a in reg["windows"][family] for a in n["ages"]),
                    "Invalid nomination")
        return q, dict(queue_sha=checksum, registration_sha=registration, blocks=len(blocks),
                       admitted=len(admitted), nominated=len(q["nominations"]))
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise Hold(f"Invalid queue evidence: {exc}") from exc


def stable_queue(path):
    """For an independently verified inactive service. No final save is inferred."""
    path = Path(path)
    _, result = _snapshot(path)
    require(_snapshot(path)[1] == result, "Inactive queue changed")
    return dict(result, proof="static")


def _events(fd):
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return
        require(chunk, "Lost queue watcher")
        pos = 0
        while pos < len(chunk):
            require(len(chunk)-pos >= _EVENT.size, "Truncated queue event")
            wd, mask, cookie, size = _EVENT.unpack_from(chunk, pos)
            pos += _EVENT.size
            require(wd > 0 and not mask & _LOST and pos+size <= len(chunk), "Lost queue events")
            yield mask, cookie, chunk[pos:pos+size].split(b"\0", 1)[0]
            pos += size


def _replacements(events):
    writes, moves, saves = {}, {}, []
    for mask, cookie, name in events:
        if name.startswith(b".writing-"):
            if mask & _CREATE:
                writes[name] = "created"
            elif mask & _MODIFY and name in writes:
                writes[name] = "written"
            elif mask & _CLOSE_WRITE and writes.get(name) == "written":
                writes[name] = "closed"
            elif mask & (_TO | _DELETE):
                writes.pop(name, None)
            elif mask & _FROM and writes.pop(name, None) == "closed":
                moves[cookie] = name
        if name == b"queue.json":
            require(mask == _TO and cookie and cookie in moves, "Unexpected queue mutation")
            saves.append(dict(cookie=cookie, temporary=os.fsdecode(moves.pop(cookie))))
    require(len(saves) == 2, "Missing or unexpected queue saves before admission")
    return saves


class QueueProof:
    """Open before releasing the parked owner. Verify once when it blocks on flock."""
    def __init__(self, path):
        self.path = Path(path)
        require(self.path.name == "queue.json", "Unexpected queue name")
        self.fd = self.directory = None
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            self.directory = os.open(self.path.parent, os.O_DIRECTORY | os.O_CLOEXEC)
            self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if self.fd < 0 or libc.inotify_add_watch(self.fd, os.fsencode(self.path.parent), _WATCH) < 0:
                raise Hold(f"Cannot watch queue: {os.strerror(ctypes.get_errno())}")
            self.initial, self.summary = _snapshot(self.path)
        except BaseException:
            self.close()
            raise

    def verify(self):
        require(self.fd is not None, "Closed queue proof")
        try:
            try:
                os.fsync(self.directory)
                synced = True
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                    raise
                synced = False
            final, summary = _snapshot(self.path)
            saves = _replacements(_events(self.fd))
            require(os.path.samestat(self.path.parent.stat(), os.fstat(self.directory))
                    and self.summary["registration_sha"] == summary["registration_sha"],
                    "Queue location or registration changed")
            # All reconciled exits must be clean, so even failure counters must
            # stay fixed. Only validation and publication metadata may advance.
            expected = dict(self.initial, nominations=final["nominations"], packages=final["packages"])
            require(digest(expected) == digest(final)
                    and all(final["nominations"].get(k) == v for k, v in self.initial["nominations"].items())
                    and set(self.initial["packages"]) <= set(final["packages"]), "Queue history diverged")
            return dict(summary, proof="live", initial_sha=self.summary["queue_sha"],
                        directory_synced=synced, replacements=saves)
        finally:
            self.close()

    def close(self):
        for name in ("fd", "directory"):
            handle = getattr(self, name)
            if handle is not None and handle >= 0:
                os.close(handle)
            setattr(self, name, None)
