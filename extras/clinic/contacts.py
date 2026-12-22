"""Audit where new unaided race practice went without using exam scores for selection."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path

from academy.analysis import save
from academy.train import sha
from clinic import replicate as r

HOME = Path(__file__).parent/"evidence"
OUT = HOME/"opportunities"
COLUMNS = "parent arm slot started bar_hits falls clean_proxies".split()


def stats(group,stage):
    # Practice counters are cumulative. Report increments for each half and the full budget.
    last = group[stage-1]
    def delta(col):
        return int(last[col])-(int(group[15][col]) if stage==32 else 0)
    return {col:delta(col) for col in COLUMNS[3:]}


def activity(root):
    data = HOME/"approach"
    p = root/r.SOURCES["approach"]/"progress.csv"
    receipt = json.loads((data/"receipt.json").read_text())
    assert sha(p)==receipt["files"][p.name]
    with p.open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for seed in receipt["parents"]:
        for arm in receipt["arms"]:
            group = [v for v in rows if int(v["parent"])==seed and v["arm"]==arm]
            assert [int(v["slot"]) for v in group]==list(range(1,33))
            for col in COLUMNS[3:]:
                a = [int(v[col]) for v in group]
                assert a==sorted(a)
            for stage in (16,32):
                out.append(dict(parent=seed,arm=arm,through=stage,steps=524288,**stats(group,stage)))
    assert len(out)*16==len(rows)==384
    OUT.mkdir(exist_ok=False)
    save(OUT/"counters.csv",out)
    (OUT/"counters.json").write_text(json.dumps(dict(source=sha(Path(__file__)),
         raw=sha(p),counts=sha(OUT/"counters.csv")),indent=2)+"\n")


def compare():
    record = json.loads((OUT/"counters.json").read_text())
    assert record["source"]==sha(Path(__file__))
    assert record["counts"]==sha(OUT/"counters.csv")
    assert record["raw"]==r.doc(HOME/"approach/receipt.json")["files"]["progress.csv"]
    with (OUT/"counters.csv").open() as f:
        counts = list(csv.DictReader(f))
    for is_line in (False,True):
        use = [d for d in counts if d["arm"].endswith("-line")==is_line]
        assert len(use)==12 and len({(d["parent"],d["arm"],d["through"]) for d in use})==12
        print("Line" if is_line else "Base", {k:sum(int(d[k]) for d in use) for k in ["steps",*COLUMNS[3:]]})
    for experiment in ("approach","adviser"):
        where = HOME/experiment
        with gzip.open(where/"starts.csv.gz","rt") as f:
            rows = list(csv.DictReader(f))
        with (where/"summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        for rec in summary:
            g = [d for d in rows if (d["parent"],d["arm"],d["mark"])==
                 (rec["parent"],rec["arm"],rec["mark"])]
            assert sorted(map(lambda v:int(v["key"]),g))==list(range(425004,425028))
            assert int(rec["legal"])==sum(int(z["success"]) for z in g)
            for k,key in enumerate(["one","two","three"],1):
                assert int(rec[key])==sum(int(z["prefix"])>=k for z in g)
        print(experiment,"legal finishes and all three prefix totals checked for",len(rows),"races")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--from-logs",type=Path)
    args = p.parse_args()
    if args.from_logs:
        activity(args.from_logs)
    compare()
