"""Aggregate paired starts first. Keep all failures in the win denominator."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from sys import argv

ROOT=Path(__file__).resolve().parents[1]/"results/s80"
TRAIN=("seven","varied","pace","gauge")
NEW=("usual","repeat","vault40")


def read(file):
    times=defaultdict(dict)
    with (ROOT/(file+".csv")).open() as f:
        for r in csv.DictReader(f):
            name=r["name"]
            if "/" in name:
                name=name.split("/")[1]
            elif r["read"]!="true":
                name+=r["read"]
            if r["old"]=="1":
                name+="old"
            k=(int(r["key"]),r["family"])
            assert k not in times[name]
            times[name][k]=int(r["time"]) if r["time"] else None
    assert all(v.keys()==times["vault"].keys() for v in times.values())
    return times


def points(t,u):
    return int(t is not None and (u is None or t<=u))


def metrics(a,times,keys):
    valid=[a[k] for k in keys if a[k] is not None]
    def win(names):
        return mean(points(a[k],times[n][k]) for n in names for k in keys)
    return [len(valid)/len(keys),mean(valid)/100 if valid else 0,
            sum(t<=2000 for t in valid)/len(keys),win(TRAIN),win(NEW)]


def summary(times):
    print("arm, legal, conditional seconds, by 20s, training opponents, transfer opponents")
    for n,a in sorted(times.items()):
        print(n,*(round(x,4) for x in metrics(a,times,a.keys())))


if __name__=="__main__":
    for file in argv[1:]:
        summary(read(file))
