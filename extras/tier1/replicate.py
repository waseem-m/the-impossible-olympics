"""Replay a fresh experiment from the documented parent and search decisions.

This entry point cannot overwrite an existing experiment. The rehearsal and score
checks do not call it. It only runs long training with an explicit --train flag.
"""
import argparse
from pathlib import Path

from tier1.common import HERE, SEEDS, read, sha, root, save, check_space, rows
from tier1.calibrate import select
from tier1.obstacles import source_actor
from tier1.refinement import recovery_source
from tier1.train import checkpoint
from tier1.rewind import previous, summarize
from tier1.graph import plan, preflight, run


def inputs():
    evidence = HERE/"evidence"
    for seed in SEEDS["cat"]:
        checkpoint("cat", "T1", seed)
    early = read(evidence/"sd1-screen.json")
    assert len(early["screened"]) == 10
    qualified = []
    for a in early["screened"]:
        profiles = a["ages"]
        best = min((x for x in profiles if x["age"] <= profiles[-1]["age"]-256),
                   key=lambda r: (-r["legal"],r["age"]))
        assert a["nominated"] == best["age"]
        if best["legal"] >= 8 and best["legal"] - profiles[-1]["legal"] >= 4:
            assert a["early"]["hash"] == best["hash"]
            assert a["late"]["hash"] == profiles[-1]["hash"]
            if a["early"]["legal"] >= 12 and a["early"]["legal"]-a["late"]["legal"] >= 4:
                qualified.append(a)
        assert a["eligible"] == (a in qualified)
    assert early["selected"] == qualified[0]
    recovery_source(qualified[0])
    result = {"sd1/screen/decision.json": evidence/"sd1-screen.json"}
    for b in SEEDS:
        path = evidence/(b+"-calibration.json")
        record = read(path)
        x = record["selected"]
        assert record["rules"] == sha(HERE/"HURDLES.md")
        assert select(record["screened"]) == x
        assert sha(source_actor(x["parent"])) == x["sha"]
        result["living/"+b+"/calibration/decision.json"] = path
    rewind = read(evidence/"rewind.json")
    assert rewind["old"] == previous()
    assert rewind["earlier"] == summarize(rows(evidence/"alternatives.csv"))
    assert not rewind["passed"]
    return result


def prepare(dest, mapping):
    dest.mkdir(parents=True, exist_ok=False)
    for name, origin in mapping.items():
        path = dest/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as target:
            target.write(origin.read_bytes())
        assert sha(path) == sha(origin)


def execute(state, workers, resume):
    mapping = inputs()
    dest = root()
    check_space()
    lock = state/"inputs.json"
    recipe = dict(protocol=sha(HERE/"PROTOCOL.md"), rules=sha(HERE/"HURDLES.md"),
                  decisions={k:sha(v) for k,v in mapping.items()})
    if resume:
        assert read(lock) == recipe
        for path,digest in recipe["decisions"].items():
            assert sha(dest/path) == digest
        assert read(dest/"replication.json") == recipe
    else:
        if dest.exists() or state.exists():
            raise FileExistsError("Use a fresh unpacked project and unused state directory.")
        state.mkdir(parents=True)
        prepare(dest,mapping)
        save(lock,recipe)
        save(dest/"replication.json",recipe)
    for stage in ("core","rewind","coaches","hurdles","running"):
        preflight(stage)
        run(plan(stage),state/stage,workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",action="store_true",help="Start the finite registered fits in a fresh checkout")
    p.add_argument("--state",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,11),default=4)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.train:
        if not args.state:
            p.error("--train requires an explicit local --state directory")
        execute(args.state.resolve(),args.workers,args.resume)
    elif args.state or args.resume:
        p.error("--state and --resume apply only with --train")
    else:
        print("Verified three archived Earth runners, two courses, the earlier hurdle self,")
        print("and the original and expanded decisions." if inputs() else "No inputs.")
        print("No training or examination launched.")
