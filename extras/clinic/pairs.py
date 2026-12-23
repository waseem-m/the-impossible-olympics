"""Separate, preassigned replication of the assistance experiment."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

from clinic import adviser as ad, compare

PEERS = tuple(range(3305,3317))
ARMS = ("demo-original","query-original","demo-preview","query-preview")
STARTS = range(430000,430048)


def teach(root,workers):
    root.mkdir(parents=True,exist_ok=True)
    jobs = []
    for seed in PEERS:
        for arm in ARMS:
            path = root/ad.name("academy",seed,arm)
            if (path/"complete.json").exists():
                with ad.Students(seed=seed) as cohort:
                    student,proof = cohort.source("academy",128)
                    compare.check_fit(path,"adviser",arm,student,proof,ad.MARKS,STARTS)
                continue
            if path.exists():
                raise RuntimeError(f"Preserve an interrupted run separately before resuming {path.name}")
            jobs.append((root,"academy",seed,arm,ad.MARKS))
    with get_context("fork").Pool(workers) as pool:
        for result in pool.imap_unordered(ad.fit,jobs):
            print("complete",*result,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("phase",choices=("train","grade"))
    p.add_argument("root",type=Path)
    p.add_argument("--dest",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.phase=="train":
        teach(a.root,a.workers)
    elif not a.dest:
        p.error("Pass --dest for the grade folder")
    else:
        compare.grade(a.root,a.dest,"adviser",a.workers,students=PEERS,arms=ARMS,keys=STARTS)
