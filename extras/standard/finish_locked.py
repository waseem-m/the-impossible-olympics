"""One finite handoff for the local 22 Dec snapshot. Never start the original trainers.

Each consumer takes completed producer receipts, uses the locked study CLIs in
separate release checkouts, and refuses to replace existing output. Only the
owner of this snapshot needs this file, not users verifying public records.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time
from .files import MEM, WORK, OUT, install, sha
from .priority import await_exit, guard, free

CUES=WORK/"cues-release/extras"
SRC=WORK/"the-impossible-olympics/extras/results/memory"
R=Path("results/memory")
DST=MEM/R
BATCH=OUT/"handoff"
GROUP=(4107,4108,4115,4116)
NEW=(4107,4108,*range(4109,4117))
STUDY=("plain","coach","recent","review","late")
FIELD=("direct","progressive")


def duplicate(old,new):
    assert old.resolve()!=new.resolve()
    assert new.resolve().is_relative_to(DST) or new.resolve().is_relative_to(CUES/"cues/evidence/group")
    if old.is_dir():
        for p in sorted(old.rglob("*")):
            if p.is_file():
                assert not p.is_symlink()
                duplicate(p,new/p.relative_to(old))
        return
    if not new.is_file():
        install(new,old.read_bytes())
    assert sha(old)==sha(new)


def stage(names):
    for name in names:
        for item in (SRC/name).iterdir():
            if item.name=="grades":
                continue
            if item.is_dir() and not (item/"complete.json").is_file() and name not in (
                    "long-check","interruption-1","interruption-2"):
                continue
            if item.is_file() and item.suffix not in (".csv",".json"):
                continue
            duplicate(item,DST/name/item.name)


def after(root,*flags):
    await_exit([root/(f+".exit") for f in flags])


def run(*args,cwd=MEM):
    guard()
    begin=time.monotonic()
    print("Running",*args,free(),flush=True)
    env=dict(os.environ,OLYMPICS_MEMORY_EXTRAS=str(MEM))
    subprocess.run(["./run",*map(str,args)],cwd=cwd,env=env,check=True)
    print("Completed",round(time.monotonic()-begin,2),flush=True)


def block(folder,flags,*seeds):
    run("-m","cues.collect","results/cues/"+folder,"--part","group",
        "--seeds",*seeds,"--methods",*flags,"--workers",3,cwd=CUES)
    duplicate(CUES/"results/cues"/folder,CUES/"cues/evidence/group"/folder)


def short():
    after(SRC,"study-1r","study-2r","follow-4105")
    stage(("study","restarts","study/grades","interruption-1","interruption-2"))
    assert len(list((DST/"study").glob("*/complete.json")))==80
    args=("--seeds",*GROUP,"--workers",12)
    run("-m","memory.restart","train",R/"study",R/"restarts",*args)
    run("-m","memory.restart","grade",R/"study",R/"restarts",*args)
    run("-m","memory.study","grade",R/"study","--weight",30,*args,"--output",R/"group4")
    duplicate(DST/"group4",DST/"study/grades")
    block("study-4107",STUDY,*GROUP)


def field():
    after(SRC,"field")
    stage(("field","extra-transfer","extra-grades"))
    assert len(list((DST/"field").glob("*/complete.json")))==32
    run("-m","memory.extension","transfer",R,"--seeds",*range(4113,4117),"--workers",6)
    for k in (4109,4113):
        block("field-"+str(k),FIELD,*range(k,k+4))


def long():
    after(SRC,"long-first")
    stage(("long","long/grades","long-check"))
    assert len(list((DST/"long").glob("*/complete.json")))==24
    run("-c",'from memory.long_exams import grade; from pathlib import Path; '
        'grade(Path("results/memory"), Path("results/memory/long-new"), (4103,4104), 7)')
    duplicate(DST/"long-new",DST/"long/grades")
    run("-m","memory.long_exams",R,"--pack")
    run("-m","memory.length_scores","--write","memory/evidence/length/summary")


def release():
    after(DST,"grades3","extension3","transfer3")
    after(BATCH,"short","field")
    after(CUES/"results/cues","probes3")
    for op in ("grade","score-transfer"):
        run("-m","memory.extension",op,R,"--seeds",*NEW,"--workers",14)
    run("-m","memory.records","--pack",R)
    run("-m","memory.analysis","--write","memory/evidence/study/summary")
    run("-m","memory.races","--pack",R,"--write","memory/evidence/races/summary")
    run("-m","cues.field","--from-memory",MEM/"memory/evidence",cwd=CUES)
    run("-m","memory.library","--source",R,"--audit","memory/evidence/geometry","--workers",10)
    after(BATCH,"long")
    run("-m","memory.length_scores","--short","--write","memory/evidence/length/matched")


if __name__=="__main__":
    jobs=dict(short=short,field=field,long=long,release=release)
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=[*jobs,"check"])
    part=p.parse_args().part
    guard()
    for tree,branch in ((MEM,"memory-results"),(CUES,"cues-results")):
        assert tree.resolve()!=SRC.parents[1] and tree.is_dir()
        found=subprocess.check_output(["git","branch","--show-current"],cwd=tree,text=True)
        assert found.strip()==branch
    if part=="check":
        print(free(),[len(list((SRC/v).glob("*/complete.json"))) for v in ("study","field","long")])
    else:
        jobs[part]()
