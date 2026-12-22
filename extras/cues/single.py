"""Reconcile the three native tests, then compare one outcome at the same time."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cues import collect as c, testbed as t
from academy.analysis import save


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    assert rows
    below = lambda col: sum(int(v[col])>=0 for v in rows)
    flag = lambda key: sum(int(r[key]) for r in rows)
    values = lambda key: np.asarray([float(v[key]) for v in rows])
    same = [(r["key"],r["mode"]) for r in rows]
    assert len(set(same))==len(same)
    native = rows[0]["mode"] in t.ORIGINAL
    return dict(n=len(rows),native=flag("native") if native else "",
                reach16=flag("reach16"),reach24=flag("reach24"),
                flat_pass=flag("flat_pass") if rows[0]["flat_pass"]!="" else "",
                falls=below("fall"),low=sum(v["cause"]=="low" for v in rows),
                tilt=sum(v["cause"]=="tilt" for v in rows),contacts=below("hit"),
                min_m=values("metres").min(),median_m=np.median(values("metres")),
                max_m=values("metres").max(),mean_m=values("metres").mean(),
                median_s=np.median(values("stop"))*.002,
                peak_m=np.median(values("peak")),flight_ms=np.median(values("longest_ms")),
                first_read=np.median(values("first"))*.008 if below("first")==len(rows) else "")


def native(first,graded):
    original = [r for r in first if r["mode"] in t.ORIGINAL]
    assert len(original)==144
    index = {(r["skill"],int(r["key"])):r for r in graded if r["arm"]=="coach" and
             int(r["unit"])==128 and int(r["seed"])==4101 and r["skill"] in t.ORIGINAL}
    assert len(index)==144 and set(index)=={(r["mode"],int(r["key"])) for r in original}
    for r in original:
        row = index[r["mode"],int(r["key"])]
        assert round(float(r["metres"]),5)==float(row["metres"])
        assert row["success"]==r["native"]
        assert all(r[k]==row[k] for k in ("stop","fall","hit","status"))
    return [dict(method="coach",seed=4101,unit=128,skill=m,
                 **summarize([r for r in original if r["mode"]==m])) for m in t.ORIGINAL]


def paired(rows):
    result = []
    for key in t.KEYS24:
        by = {r["mode"]:r for r in rows if int(r["key"])==key}
        virtual,real = by["stride"],by["race"]
        assert all(x in by for x in t.BASIC)
        same = virtual["poses"]==real["poses"]
        margin = min(float(virtual[f"gap{i}"]) for i in (1,2,3))
        result.append(dict(key=key,virtual=int(virtual["native"]),physical=int(real["native"]),
                           both=int(virtual["native"]==real["native"]=="1"),
                           equal_trajectory=int(same),equal_actions=int(virtual["actions"]==real["actions"]),
                           overlap=int(margin< -1e-9),closest_mm=1000*margin,hit=int(real["hit"]),
                           flat_fall_m=float(by["flat8"]["metres"]),flat_fall_s=int(by["flat8"]["stop"])*.002,
                           first_cue_s=int(by["cue12"]["first"])*.008,
                           first_only_m=float(by["first"]["metres"]),
                           later_same=int(by["flat12"]["poses"]==by["later"]["poses"]),
                           solid_equal=int(by["solid"]["poses"]==by["cue12"]["poses"])))
    return result


def grouped(rows):
    sets = {}
    for r in rows:
        if int(r["key"]) in t.KEYS24:
            sets.setdefault((int(r["unit"]),r["mode"]),[]).append(r)
    out = []
    for (u,m),block in sorted(sets.items()):
        assert len(block)==len(t.KEYS24)
        out.append(dict(unit=u,mode=m,**summarize(block)))
    return out


def from_ledger(index):
    """Check earlier tests of the selected student without conditioning on a good outcome."""
    rows = [r for r in index if r["arm"]=="coach" and int(r["unit"]) in t.HOURS and
            int(r["seed"])==4101 and int(r["key"]) in t.KEYS24 and r["skill"] in ("run","race")]
    out = []
    for u in t.HOURS:
        item = {"unit":u}
        for m in ("run","race"):
            g = [r for r in rows if int(r["unit"])==u and r["skill"]==m]
            assert len(g)==len(t.KEYS24)
            item[m] = sum(int(r["success"]) for r in g)
        out.append(item)
    return out


def compute(src):
    a = c.inspect(src/"first")
    d = c.inspect(src/"signal")
    old = c.inspect(src/"old")
    transcript = read(src/"reference.csv")
    whole = a+d+old
    index = {(int(r["unit"]),int(r["key"])):r for r in transcript if r["skill"]=="run"}
    for r in whole:
        if r["mode"]=="flat8":
            ref = index[int(r["unit"]),int(r["key"])]
            assert (ref["success"],ref["stop"])==(r["flat_pass"],r["stop"])
    return {"original":native(a,transcript),"history":from_ledger(transcript),
            "results":grouped(whole),"contact":paired(a+d)}


def report(src,dest):
    results = compute(src)
    for k,rows in results.items():
        save(dest/(k+".csv"),rows)
    stages = [t.load(src/k/"receipt.json") for k in ("first","signal","old")]
    proof = dict(source=t.sha(Path(__file__)),reference=t.sha(src/"reference.csv"),
                 inputs=[v["digest"] for v in stages], tables={p.name:t.sha(p) for p in sorted(dest.iterdir())},
                 cpu=sum(v["cpu"] for v in stages),jobs=sum(v["rows"] for v in stages),
                 moves=sum(v["commands"] for v in stages),additional_native_replays=6)
    with (dest/"receipt.json").open("x") as f:
        json.dump(proof,f,indent=2)
        f.write("\n")


def reference(file,dest):
    rows = read(file)
    keep = [v for v in rows if v["arm"]=="coach" and int(v["unit"]) in t.HOURS
            and v["skill"] in t.ORIGINAL and int(v["seed"])==4101]
    save(dest/"reference.csv",keep)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--base",type=Path,default=t.RECORD/"case")
    p.add_argument("--grade",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    output = args.base/"summary"
    if args.grade:
        reference(args.grade,args.base)
    if args.write:
        output.mkdir(exist_ok=False)
        report(args.base,output)
    with TemporaryDirectory() as tmp:
        report(args.base,Path(tmp))
        for part in Path(tmp).iterdir():
            assert part.read_bytes()==(output/part.name).read_bytes(),part.name
    print((output/"original.csv").read_text())
    print("All summary and audit records verified")
