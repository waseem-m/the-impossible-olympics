"""Recover only missing P5 grades from a complete set of fitted models.

Run with an empty STANDARDS_OUT and the original output directory as argument.
Requires the same frozen research libraries and the 40 original snapshots.
"""

from argparse import ArgumentParser
from pathlib import Path
import time

from archive_store import bind
from standard import factorial as f, priority
from standard.files import OUT, dump, read, sha, data, install, weight


def restore(origin):
    assert __debug__ and origin.resolve() != OUT and not OUT.exists()
    priority.guard()
    OUT.mkdir(parents=True, exist_ok=False)
    bind(f.BULK, expected=64 << 20)
    saved, missing = {}, []
    start = time.monotonic()
    for case in f.CASES:
        tag = f.label(case)
        stamps = origin / "pilot" / tag
        files = origin / "factorial" / tag
        receipt = read(stamps / "receipt.json")
        assert receipt["code"] == sha(Path(f.__file__))
        assert receipt["design"] == f.courses.verify()
        assert receipt["progress"] == sha(stamps / "progress.csv")
        assert receipt["decisions"] == 1048576 and receipt["optimizer"] == 28672
        assert (receipt["seed"], receipt["schedule"], receipt["mode"]) == case
        for file in ("progress.csv", "receipt.json"):
            install(f.LOG / tag / file, (stamps / file).read_bytes())
        for age in f.AGES:
            name = f"{age}.pt"
            assert sha(files / name) == receipt["marks"][str(age)]
            install(f.BULK / tag / name, (files / name).read_bytes())
            assert sha(f.BULK / tag / name) == receipt["marks"][str(age)]
        result = files / "scores.csv.gz"
        if result.is_file():
            assert len(data(result)) == 240
            install(f.BULK / tag / result.name, result.read_bytes())
            assert sha(f.BULK / tag / result.name) == sha(result)
            saved[tag] = sha(result)
        else:
            missing.append(case)
    f.audit()
    assert missing
    # Match each cache collision to the corresponding actor bytes. A missing or
    # mismatched old cache is an error. Do not write to the original directory.
    witnesses = {}
    for case in missing:
        tag = f.label(case)
        item = f.catalog.register(weight(f.BULK / tag / "0.pt"), "clinic:" + case[2])
        name = item["actor"] + ".npz"
        path = origin / "bank" / name
        assert path.is_file() and sha(path) == sha(OUT/"bank"/name)
        witnesses[tag] = dict(actor=item["actor"], payload=sha(path))
        print("Validated shared initial actor", tag, item["actor"], flush=True)
    fresh = {}
    for case in missing:
        assert f.grade(case) == 240
        tag = f.label(case)
        fresh[tag] = sha(f.BULK / tag / "scores.csv.gz")
    f.summarize()
    dump(OUT / "pilot" / "recovery.json", dict(
        preserved=saved, graded=fresh, new_trials=len(fresh)*240, extra_training=0,
        initial_cache=witnesses, seconds=time.monotonic()-start,
        aggregate=sha(f.LOG/"aggregate.csv"), gate=sha(f.LOG/"gate.json"),
        attempts=sha(f.BULK/"all.csv.gz"), implementation=sha(Path(__file__))))
    print("Preserved", len(saved), "graded", len(fresh), "new fits", 0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("origin", type=Path)
    restore(parser.parse_args().origin)
