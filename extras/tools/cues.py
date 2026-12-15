"""Run or summarize the exploratory height intervention checks."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

def show(path):
    def load(name):
        with (path/(name+".csv")).open() as f:
            return list(csv.DictReader(f))
    branches=load("branches")
    effects=load("paired")
    print("Source                      n   moves   marker gap, cm  high>low  high gain   actual jumps low mid high    high hit")
    for name in dict.fromkeys(row["source"] for row in effects):
        rr=[r for r in effects if r["source"]==name]
        gg=[100*float(r["marker_gap_difference"]) for r in rr]
        groups=defaultdict(list)
        for r in branches:
            if r["source"]==name:
                groups[r["branch"]].append(r)
        def count(rs,k):
            return str(sum(int(r[k]) for r in rs)) if rs else "-"
        print(f"{name:<27s} {len(rr):3d} {count(rr,'control_response'):>5s} {mean(gg):9.2f} "
              f"{sum(d>.01 for d in gg):11d} {count(rr,'high_jump_difference'):>10s}     "
              f"{count(groups['low'],'jump'):>6s} {count(groups['mid'],'jump'):>4s} {count(groups['high'],'jump'):>4s} {count(groups['high'],'hit'):>11s}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--entries",type=Path)
    p.add_argument("--start",type=int,default=91001)
    p.add_argument("-n",type=int,default=24)
    p.add_argument("-j",type=int,default=3)
    p.add_argument("--fast",action="store_true")
    args=p.parse_args()
    if args.entries:
        assert 90000<=args.start and args.start+args.n<=93000 and args.n>0
        from probe import group
        entries=[row[:3] for row in json.loads(args.entries.read_text())]
        group(entries,range(args.start,args.start+args.n),args.folder,workers=args.j,fast=args.fast)
    show(args.folder)

