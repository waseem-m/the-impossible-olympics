"""Descriptive decomposition of running scores, with all early stops retained.

This is an arithmetic split of distance after seeing the primary results.
It never selects a policy, filters a slow start, or estimates a causal effect.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from tier1.tables import HOME, tidy, unpack
from tier1.readout import E


def segments():
    groups=defaultdict(list)
    for name in ("cat-running","biped-running"):
        base=unpack(HOME/"scores", name)
        hz=20 if name=="cat-running" else 125
        for entry in base["records"]:
            if entry["kind"]!="final" or entry["arm"]=="parent":
                continue
            data=[row for row in entry["rows"] if row["event"] in E[4:]]
            assert len(data)==480
            for row in data:
                n=row["commands"]
                a=round(row["onset"]*hz)
                b=a+7*hz
                assert (n>a)==bool(row["reached"])
                assert (n>b)==bool(row["restored"])
                if n<=a:
                    assert row["at_a"]==row["metres"]
                if n<=b:
                    assert row["at_b"]==row["metres"]
                assert row["recovery"]==row["at_b2"]-row["at_b"]
                assert sum(row["applied"][1:])==min(7*hz,max(0,n-a))
                for key in [entry["seed"],"all"]:
                    groups[name,entry["arm"],key].append(row)
    for (name,arm,block),rr in groups.items():
        assert len(rr)==(1440 if block=="all" else 480)
        hz=20 if name=="cat-running" else 125
        out=dict(group=name,arm=arm,block=block,n=len(rr),reached=sum(q["reached"] for q in rr),
                 restored=sum(q["restored"] for q in rr),finished=sum(q["survive"] for q in rr),
                 seconds_changed=fmean(sum(q["applied"][1:])/hz for q in rr),
                 before=fmean(q["at_a"] for q in rr),changed=fmean(q["at_b"]-q["at_a"] for q in rr),
                 recovery=fmean(q["recovery"] for q in rr),
                 remaining=fmean(q["metres"]-q["at_b2"] for q in rr),
                 final=fmean(q["metres"] for q in rr))
        assert abs(sum(out[k] for k in ("before","changed","recovery","remaining"))-out["final"])<1e-9
        yield out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path,default=HOME/"segments.csv")
    opt=p.parse_args()
    buf=tidy(list(segments()))
    if opt.check:
        assert opt.out.read_bytes()==buf
    else:
        with opt.out.open("xb") as f:
            f.write(buf)
    print("Verified early stops, changed exposure and additive distances for 8 sets of runners.")
