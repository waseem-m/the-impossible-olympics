"""Publish a small static data file for the no-server player. No generated values."""
import argparse
import csv
import json
import numpy as np
from arena import schedule
from protocol import ROOT, check

CHANNELS=("algorithm_summary","algorithm_seed","cadence_seed","noise","variance_seed","paired","contrasts",
          "directions","medals","cells","seed_event","endurance_overall","walker_test","gauge_means",
          "absolute","repeat_estimates","components_seed","transfer_seed","validation_curve_seed",
          "credit_spread","mc_extended_test","endurance_curve","grip","walker_transfer","lengths","reliability",
          "walker_forks_summary","bank_check")
SCENES=("qualifier","moon","butter","sleepy","medley","reverse","ghost","growth","swap","physics","methods","stride","loophole","rewards")
OUT=ROOT/"classroom"


def convert(v,k):
    if k in ("track","script","order"):
        return v  # Race codes can start with one or more zeroes.
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return v


def csv_data(source):
    with source.open() as file:
        return [{k:convert(v,k) for k,v in row.items()} for row in csv.DictReader(file)]


def data(name):
    return csv_data(ROOT/"generated"/"tables"/(name+".csv"))


def publish(dev=False):
    check()
    j=schedule("Jolt",101,0)
    a=schedule("Atlas",101,0)
    steps=np.flatnonzero((np.diff(j,axis=0)!=0).any(1))+1
    pilot=np.load(ROOT/"design"/"pilot"/"jolt-episode.npz")
    assert np.array_equal(j[:,0],pilot["w"])
    assert steps[0]==38 and np.array_equal(a[0],j[0]) and np.all(a==a[0])
    assert np.all(np.sort(j,1)==[0,0,0,1,2,3])
    x=dict(tape=j.tolist(),transitions=steps.tolist(),pilot=data("one_decision"),
           controls=data("policy_ratio")[0],inputs=pilot["obs"][22].tolist())
    for k in CHANNELS:
        try:
            x[k]=data(k)
        except FileNotFoundError:
            if not dev:
                raise
    for stage in ("grid","advance","screen"):
        x[stage]=csv_data(ROOT/"evidence"/stage/"summary.csv")
    side=ROOT/"stadium"/"cache"/"loophole.json"
    if side.exists() or not dev:
        x["loophole"]=json.loads(side.read_text())["readings"]
    proof=json.loads((ROOT/"stadium"/"cache"/"verified.json").read_text())
    x["results"]={name:{k:proof[name][k] for k in ("metres","a","b","seed")}
                  for name in [*map(str,range(6)),"swap1","swap2","ghost","growth"]}
    for i in range(6):
        x["results"][str(i)]["points"]=proof[str(i)]["points"]
    x["clips"]=[v for v in SCENES if (ROOT/"stadium"/"video"/(v+".mp4")).exists()]
    if not dev:
        assert len(x["clips"])==len(SCENES)
        x["reels"]={}
        for name in [*SCENES,"cup-moon","cup-ice","live-legs","live-cup"]:
            live=name.startswith("live-")
            base=ROOT/"generated"/("display/20-81001" if live else "media")
            metadata=json.loads((base/(name+".json")).read_text())
            assert metadata["frames"]==round(50*metadata["seconds"])>0
            relative="generated/showreel/" if live else "stadium/video/"
            src=relative+name+".mp4"
            assert (ROOT/src).is_file()
            x["reels"][name]=dict(path="../"+src,seconds=metadata["seconds"])
    (OUT/"facts.js").write_text('window.OLYMPICS = '+json.dumps(x,separators=(',',':'),allow_nan=False)+';\n')
    print("Available",list(x),x["clips"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development",action="store_true")
    publish(p.parse_args().development)
