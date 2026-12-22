"""Resolve the longer-budget resource rule from timestamps only, before grading."""
from argparse import ArgumentParser
from datetime import datetime, UTC
import csv
import json
from pathlib import Path
import shutil
from time import time

from memory.longer import WAVES
from memory.train import UPDATES

BEGIN = datetime(2026,12,22,1,tzinfo=UTC).timestamp()
END = BEGIN + 7200
THRESHOLD = 1.05
GIB = 1024**3


def slots(folder):
    """Locate completion of each slot using its logged elapsed time and first checkpoint."""
    with (folder / "progress.csv").open() as f:
        progression = [float(row["seconds"]) for row in csv.DictReader(f)
                       if row.get("seconds") and int(row["update"]) % UPDATES == 0]
    anchor = min(int(p.stem) for p in folder.glob("*.pt") if p.stem.isdigit() and
                 0 < int(p.stem) <= len(progression))
    # That checkpoint follows the corresponding log write in the same trainer call.
    origin = (folder/f"{anchor}.pt").stat().st_mtime - progression[anchor-1]
    assert abs(origin-(folder/"0.pt").stat().st_mtime)<90.
    return [origin+s for s in progression],anchor


def check(doc):
    assert doc["begin_utc"]=="2026-12-22 01:00" and doc["end_utc"]=="2026-12-22 03:00"
    names = set()
    for r in doc["timings"]:
        assert r["study"] in ("study","field","long")
        assert (r["study"],r["fit"]) not in names
        names.add((r["study"],r["fit"]))
        assert r["anchor"] in (6,9,12) and 0 <= r["before"] <= r["through"] <= 768
        assert r["through"] - r["before"] == r["completed"]
    assert len(names) >= 40
    total = sum(r["completed"] for r in doc["timings"])
    assert total == doc["slots"] and doc["slots_per_second"]==total/7200
    more = total/7200 >= THRESHOLD and doc["bytes_free"]>20*GIB
    assert doc["extra"] == more
    assert doc["seeds"] == list(WAVES[0]+(WAVES[1] if more else ()))
    return tuple(doc["seeds"])


def decide(root):
    if time() < END+120:
        raise ValueError("Wait until the timing window has closed and writers have flushed.")
    rows = []
    for study in ("study","field","long"):
        for file in sorted((root/study).glob("*/progress.csv")):
            folder = file.parent
            if (folder/"0.pt").stat().st_mtime >= END+90:
                continue
            times,anchor = slots(folder)
            if not (folder/"complete.json").exists() and times[-1]<END:
                raise ValueError("No closing slot yet. Check the in-flight log.")
            before = sum(t<BEGIN for t in times)
            after = sum(t<END for t in times)
            rows.append(dict(study=study,fit=folder.name,anchor=anchor,before=before,through=after,
                             completed=after-before))
    total = sum(r["completed"] for r in rows)
    free = shutil.disk_usage(root).free
    extra = total/7200 >= THRESHOLD and free>20*GIB
    doc = dict(begin_utc="2026-12-22 01:00",end_utc="2026-12-22 03:00",timings=rows,
               slots=total,slots_per_second=total/7200,bytes_free=free,extra=extra,
               seeds=list(WAVES[0]+(WAVES[1] if extra else ())))
    check(doc)
    return doc


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--source",type=Path)
    a = p.parse_args()
    if a.source:
        record = decide(a.source)
        with a.file.open("x") as f:
            json.dump(record,f,indent=2)
            f.write("\n")
    doc = json.loads(a.file.read_text())
    print(check(doc),doc["slots"],"slots",doc["slots_per_second"],"slots/s",doc["bytes_free"]/GIB,"GiB free")
