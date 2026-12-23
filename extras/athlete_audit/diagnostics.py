"""Summarize Leap intervention comparisons and paired uncertainty."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

from athlete_audit.benchmark import read
from athlete_audit.report import paired


def values(rows):
    return {k: fmean(r[k] for r in rows) for k in
            ("metres","survive","time","d1","d2","retained_speed","tilt_rms_first_two")}


def suite(folder, destination):
    rows=read(folder/"leap-diagnostic.json")
    groups=defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("name","event","clock","warning","ghost"))
        assert r["key"] not in groups[key]
        groups[key][r["key"]] = r
    with (destination/"leap-diagnostic.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["checkpoint","event","clock_seconds","warning","ghost_cues","starts","distance_m",
                    "survivors","active_s","distance_1s","distance_2s","metres_per_active_second","early_pitch_rms"])
        for key,group in groups.items():
            v=values(group.values())
            w.writerow([*key,len(group),v["metres"],sum(r["survive"] for r in group.values()),
                        *[v[k] for k in ("time","d1","d2","retained_speed","tilt_rms_first_two")]])
    main=("Leap","earth",20,False,False)
    medley=("Leap","moon_ice",20,False,False)
    compare={"Leap versus Tempo":(("Tempo","earth",20,False,False),main),
             "Leap versus Stride":(("Stride","earth",20,False,False),main),
             "Leap versus Switch":(("Switch","earth",20,False,False),main),
             "Leap versus inherited parent":(("horizon/fast/256","earth",20,False,False),main),
             "Leap 12-second clock":(main,("Leap","earth",12,False,False)),
             "Leap 40-second clock":(main,("Leap","earth",40,False,False)),
             "Leap ghost hurdle cues":(main,("Leap","earth",20,False,True)),
             "Leap versus Flux medley":(("Flux","moon_ice",20,False,False),medley),
             "Flux warning on":(("Flux","moon_ice",20,False,False),("Flux","moon_ice",20,True,False)),
             "Switch warning on":(("Switch","moon_ice",20,False,False),("Switch","moon_ice",20,True,False))}
    with (destination/"leap-contrasts.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["contrast","metric","paired_delta","low95","high95"])
        for name,(a,b) in compare.items():
            for metric in ("metres","survive"):
                mean,(lo,hi)=paired(groups[a],groups[b],metric)
                w.writerow([name,metric,mean,lo,hi])
                if metric=="metres":
                    print(f"{name}: {mean:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    ancestry=read(folder/"leap-ancestry.json")
    evidence={k:v for k,v in ancestry.items() if not k.endswith("recipe")}
    from athlete_audit.benchmark import put
    put(destination/"leap-ancestry.json",evidence)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    suite(a.folder,a.destination)
