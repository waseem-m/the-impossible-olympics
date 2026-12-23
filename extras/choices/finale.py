"""Offline closing comparison. Views use one preregistered example and the entire paired exam."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/"evidence/both"
METHODS = ("parent","new","memory3","mixed")
RUNNERS = ("leg","all")
SEED, KEY = 7105, 387500


def read(name):
    with (ROOT/name).open() as file:
        return list(csv.DictReader(file))


def data():
    one = [r for r in read("live/played.csv") if int(r["seed"])==SEED and int(r["key"])==KEY
           and r["signal"] in ("parent","reached") and r["method"] in METHODS]
    group = [r for r in read("scores/summary.csv") if r["signal"]=="reached" and r["method"] in METHODS]
    assert len(one)==8 and len(group)==4
    by = {r["method"]:r for r in group}
    cases = {(r["method"],r["runner"]):r for r in one}
    single,all_cases = [],[]
    for a in METHODS:
        pair = [cases[a,v] for v in RUNNERS]
        single.append([float(r["metres"]) for r in pair])
        all_cases.append([float(by[a][v+"_metres"]) for v in RUNNERS])
        assert abs(sum(all_cases[-1])/2-float(by[a]["equal"]))<1.e-10
    tests = [v for v in read("scores/contrasts.csv") if v["primary"]=="1"]
    p,n,m,_ = all_cases
    for row in tests:
        diff = dict(acquisition=p[1]-m[1],retention=p[0]-m[0],consolidation=(sum(n)-sum(m))/2)
        assert abs(diff[row["comparison"]]-float(row["mean_m"]))<1.e-10
    assert len(tests)==3 and all(v["passed"]=="1" for v in tests)
    assert single[2][0]==single[0][0] and single[2][1]>single[0][1]
    return [single, all_cases]


def page():
    template = (HERE/"finale.html.in").read_text()
    assert template.count("@@DATA@@")==1
    return template.replace("@@DATA@@",json.dumps(data(),allow_nan=False))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--write",action="store_true")
    dest = HERE/"The_Last_Call.html"
    content = page()
    if parser.parse_args().write:
        with dest.open("x") as out:
            out.write(content)
    assert content==dest.read_text()
    print("Checked paired decisions, summary means and all three directional differences")
