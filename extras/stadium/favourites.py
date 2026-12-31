"""Local preferences survive the launcher's disposable browser profiles."""

import fcntl
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .catalog import check, dump


class Favourites:
    def __init__(self, home, visible):
        self.path = home / "favourites.json"
        self.visible = set(visible)

    def _read(self):
        try:
            ids = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return set()
        check(
            isinstance(ids, list)
            and all(isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k) for k in ids),
            "Invalid favourites file",
        )
        return set(ids)

    def listed(self):
        return sorted(self._read() & self.visible)

    def update(self, key, starred):
        check(isinstance(key, str) and key in self.visible, "Unknown athlete")
        check(type(starred) is bool, "Invalid favourite setting")
        # Separate Stadium windows can run on different ports. Merge one change
        # under lock, retaining IDs absent from this version of the library.
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ids = self._read()
            if starred:
                ids.add(key)
            else:
                ids.discard(key)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                try:
                    tmp.write(dump(sorted(ids)))
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    os.replace(tmp.name, self.path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            return sorted(ids & self.visible)
