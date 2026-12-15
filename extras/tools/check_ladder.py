"""Repeat early high biped jumps to termination, storing the uncut trajectories."""
from pathlib import Path
import csv
import numpy as np
from practice import OUT,save
from measure import trial,spec
from extra_meet import plain

out=OUT/"examples"/"first-walk"
out.mkdir(parents=True)
for r in csv.DictReader((OUT/"selection"/"ladder1"/"results.csv").open()):
    if r["jump"]=="1" and r["height_cm"]=="32":
        key=int(r["key"])
        cfg=spec("walk",r["source"])
        dest=r["source"].split("/")[1]
        row,b=trial(*cfg,key,"walk","high",record=out/(dest+".npz"),override={"first":.32})
        print(dest,key,row["seconds"],row["jumps"],row["metres"],b[0],flush=True)
        assert b[0]["jump"]==1
        save(out/(dest+".json"),plain(dict(source=r["source"],result=row,bars=b)))
