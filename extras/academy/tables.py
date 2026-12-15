"""Validate and pack Academy exams without exporting the training archive."""
from argparse import ArgumentParser
import csv
import json

import numpy as np
from academy.environment import OUT,HOME,EXAMS,STILL,profile,pulse
from academy.examine import PASSKEYS,NOVEL,SHIFT,ARMS,SEEDS,roster
from academy.train import sha

SKILLS = (*EXAMS,*SHIFT)
STATUS = ("fall","contact","miss","timeout","invalid","pass")
SAFETY = ("","separated","unresolved","overlap")
# Integer times are 2 ms samples. A missing measurement has its own code.
COLUMNS = [
    ("arm","u1"),("seed","<u2"),("unit","u1"),("skill","u1"),("key","<u4"),
    ("success","u1"),("status","u1"),("stop","<i2"),("metres","<f8"),
    ("fall","<i2"),("hit","<i2"),("rest","u1"),("jumps","u1"),("prefix","u1"),
    ("peak","<f4"),("apex","<f4"),("off","<i2"),("land","<i2"),
    ("supports","<u2"),("leads","<u2"),("late","<u2"),("exposed","u1"),
    ("zone","i1"),("slow","i1"),("steady","i1"),
    ("approach","<f4"),("last_m","<f4"),("exit","<f4"),("sweep","u1"),("mm","<f4")
]
TYPE = np.dtype(COLUMNS)


def decode(seed,r):
    def integer(k,missing=-1):
        return int(r[k]) if r[k]!="" else missing
    def decimal(k):
        return float(r[k]) if r[k]!="" else np.nan
    a,t,u,k = r["arm"],r["skill"],integer("unit"),integer("key")
    stop,fall,hit = map(integer,("stop","fall","hit"))
    status = r["status"]
    valid = integer("success")
    assert valid==int(status=="pass")
    assert 0<stop<=profile(t)[0]*4
    assert fall in (-1,stop) and -1<=hit<=stop
    if valid:
        assert fall==hit==-1
    assert integer("exposed")==int(t=="recover" and stop>pulse(k)[0]*4)
    if t in STILL:
        rest = all(integer(name)==1 for name in ("zone","slow","steady"))
        assert integer("rest")==int(rest)
        assert valid==(rest and (t!="up" or integer("jumps")==1))
    if t in ("run","endure"):
        dx = decimal("metres")
        target = 16 if t=="run" else 40
        assert abs(dx-target)<=.00001 or valid==(fall<0 and dx>=target)
        assert 0<=integer("late")<=integer("leads")
    count = 7 if t=="long" else 3
    if t in ("stride","low","race","long","tour"):
        assert 0<=integer("prefix")<=integer("jumps")<=count
        assert (integer("finish")!=-1)==bool(valid)
        if valid:
            assert integer("finish")==stop and integer("prefix")==count
    assert (r["sweep"]!="")==bool(t=="race" and u==128 and valid)
    assert (r["audit"]=="match")==bool(t=="race" and u==128 and k==PASSKEYS.start)
    return (ARMS.index(a),seed,u,SKILLS.index(t),k,valid,STATUS.index(status),stop,decimal("metres"),
            fall,hit,integer("rest"),integer("jumps"),integer("prefix"),decimal("peak"),decimal("apex"),
            integer("off"),integer("land"),integer("supports"),integer("leads"),integer("late"),
            integer("exposed"),integer("zone"),integer("slow"),integer("steady"),decimal("approach"),
            decimal("last_m"),decimal("exit"),SAFETY.index(r["sweep"]),decimal("mm"))


def collect(folder,group,seeds,slots):
    parts = []
    for seed in seeds:
        path = folder/f"{seed}.csv"
        stamps = json.loads(path.with_suffix(".json").read_text())
        assert sha(path)==stamps[path.name]
        for k,digest in stamps.items():
            if k==path.name:
                continue
            assert sha((HOME if k.endswith(".py") else OUT)/k)==digest, k
        records = []
        with path.open() as f:
            for r,expected in zip(csv.DictReader(f),roster(group,seed,slots),strict=True):
                checkpoint,arm,u,t,k = expected
                assert (r["arm"],int(r["unit"]),r["skill"],int(r["key"]))==(arm,u,t,k)
                assert str(checkpoint.relative_to(OUT)) in stamps
                records.append(decode(seed,r))
        parts.append(np.array(records,dtype=TYPE))
    return np.concatenate(parts)


def index(array):
    """Blocks are contiguous and ordered by key. Slice once, without a dataframe dependency."""
    idx = ["seed","arm","unit","skill"]
    ends = np.flatnonzero(array[idx][1:]!=array[idx][:-1])+1
    mapping = {}
    for block in np.split(array,ends):
        row = block[0]
        entry = int(row["seed"]),ARMS[row["arm"]],int(row["unit"]),SKILLS[row["skill"]]
        assert entry not in mapping
        keys = NOVEL if entry[3] in SHIFT else PASSKEYS
        assert np.array_equal(block["key"],keys[:len(block)])
        mapping[entry] = block
    return mapping


def pack(src,out,group,seeds,slots):
    arr = collect(src,group,seeds,slots)
    blocks = index(arr)
    # The entire learned state has the same prefix in these paired lessons.
    for seed in seeds:
        for first,second,units in (("academy","no-up",(0,4,8,12,16,24,28)),
                                   ("academy","revisit",(0,))):
            for u in units:
                for task in EXAMS:
                    left = blocks[seed,first,u,task]
                    right = blocks[seed,second,u,task]
                    for field in arr.dtype.names:
                        if field!="arm":
                            np.testing.assert_array_equal(left[field],right[field])
    with out.open("xb") as f:
        np.savez_compressed(f,slots=slots,seeds=seeds,arms=ARMS,skills=SKILLS,
                            status=STATUS,safety=SAFETY,exam=arr)
    print(len(arr),"exams",len(blocks),"blocks",out.stat().st_size,"bytes")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("group")
    p.add_argument("--slots",type=int,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    a = p.parse_args()
    pack(OUT/(a.group+"-exams"),OUT/(a.group+".npz"),a.group,a.seeds,a.slots)
