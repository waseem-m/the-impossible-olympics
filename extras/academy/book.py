"""Export the interactive report card, using every paired start in its specified test."""
import argparse
import json
from pathlib import Path
import numpy as np

from academy.analysis import Review,ARMS,EARLY,CURVE,EXAMS,PROBE,PASSKEYS
from academy.environment import HOME
from academy import exploration
from academy.replay import NAMES
from academy.timetable import plan
from academy.train import sha


def chart_data(review):
    n = len(review.seeds)
    output = {}
    for a in ARMS:
        # All regular comparisons use the very same 24 starts at each age, including graduation.
        heat = np.empty((n,len(EXAMS),len(CURVE)),int)
        for j,task in enumerate(EXAMS):
            for i,u in enumerate(CURVE):
                heat[:,j,i] = review.tests(a,u,task,short=True).sum(axis=1)
        assert heat.min()>=0 and heat.max()<=len(PROBE)
        qual = review.tests(a,128,"race")
        assert qual.shape==(n,len(PASSKEYS))
        assert np.array_equal(qual[:,:len(PROBE)].sum(axis=1),heat[:,-1,-1])
        stops = review.tests(a,128,"race","stop")
        counts = qual.sum(axis=1).astype(int)
        prefix = review.tests(a,128,"race","prefix")
        # Store the time only for a legal finish. A zero sentinel marks ineligible
        # runs, including falls and late arrivals. Keep every paired key in place.
        assert np.all((stops > 0) & (stops <= 6000))
        assert np.all((0 <= prefix) & (prefix <= 3))
        assert np.all(prefix[qual == 1] == 3)
        finish = np.where(qual == 1,stops,0).astype(int)
        cleared = np.stack([(prefix >= j).sum(axis=1) for j in (1,2,3)],axis=1)
        ends = prefix.sum(axis=1).astype(int)
        assert np.array_equal(cleared.sum(axis=1),ends)
        assert np.array_equal(np.count_nonzero(finish,axis=1),counts)
        lessons = {}
        for t,u in EARLY.get(a,{}).items():
            lesson = review.tests(a,u,t)
            assert lesson.shape==(n,len(PROBE))
            lessons[t] = dict(unit=u,then=lesson.sum(axis=1).astype(int).tolist())
        output[a] = dict(heat=heat.tolist(),qual=counts.tolist(),prefix=ends.tolist(),
            finish=finish.tolist(),cleared=cleared.tolist(),lessons=lessons,
            order=[plan(a,s) for s in review.seeds])
    effects = review.primary()
    return dict(seeds=review.seeds,arms=output,names=NAMES,curve=CURVE,skills=EXAMS,
                opportunities=len(PASSKEYS),panel=len(PROBE),slots=review.slots,effects=effects)


def render(src, r):
    d = chart_data(r)
    d["source"] = sha(src)
    log = src.with_name("exploration.csv")
    d["training"] = exploration.read(log, exploration.index(src.with_name("confirm-ledger.csv")), r.seeds)
    d["diagnostics"] = sha(log)
    template = (HOME/"book.html.in").read_text()
    assert template.count("REPORT_DATA")==1
    return template.replace("REPORT_DATA",json.dumps(d,separators=(",",":"),allow_nan=False))


def publish(src, dest, verify=False):
    r = Review(src)
    assert r.seeds == list(exploration.SEEDS) and r.slots == 384
    page = render(src, r)
    if verify:
        assert dest.read_text() == page
    else:
        with dest.open("x") as f:
            f.write(page)
    print(len(r.data),"exam records",len(r.seeds),"seed pairs per contrast",sha(dest))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exam",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    publish(a.exam,a.dest,a.verify)
