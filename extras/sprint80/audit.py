"""Independent check of already-recorded races. Does not change verdicts."""
import argparse
import csv
import numpy as np
from multiprocessing import get_context
from geometry import axes, distance, verify_flight
from tools.between import sweep
from sprint80.race import ROOT, race


def audit(row):
    key=int(row["key"])
    r,e=race(row["name"],key,row["family"],row["read"],bool(int(row["old"])))
    assert (r["time"],r["jumps"],r["reason"],e.stop)==(
        int(row["time"]) if row["time"] else None,int(row["jumps"]),row["reason"],int(row["stop"]))
    q=e.trace[:e.stop+1]
    p,radii,_,dt=axes("cat",q)
    x=q[:,0]-q[0,0]
    assert dt==.01
    if r["time"] is not None:
        assert np.where(x>=80)[0][0]==r["time"] and abs(q[:,2]).max()<1.35
    gap=(p[...,1].min(axis=2)-radii).min(axis=1)
    np.testing.assert_allclose(gap,e.samples[0],atol=1e-9)
    rows=[]
    for b in e.detail:
        if not b["jump"]:
            continue
        verify_flight(gap,dt,b)
        # Restrict expensive distance calculations to the swept volume.
        edge=p[...,0]
        near=(edge.max(axis=(1,2))+radii.max()>=b["x"]-.055)&(
            edge.min(axis=(1,2))-radii.max()<=b["x"]+.055)
        lo=max(0,np.where(near)[0][0]-10)
        hi=min(len(q),np.where(near)[0][-1]+11)
        d=distance(p[lo:hi],radii,b["x"],b["height"])
        assert d.min()>=-1e-8
        # sweep uses the first root coordinate as its offset. Shift the box too.
        check=sweep("cat",q[lo:hi],b["x"]-x[lo],b["height"],d)
        rows.append([row["name"],key,row["family"],row["read"],row["time"],b["bar"],
                     b["check"],check["interpolation"],check["sampled_mm"]])
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("keys",type=int)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    with (ROOT/(args.file+".csv")).open() as f:
        data=list(csv.DictReader(f))
    ids=sorted(set(int(r["key"]) for r in data))[:args.keys]
    jobs=[r for r in data if int(r["key"]) in ids and r["old"]=="0"]
    with (ROOT/(args.file+"-audit.csv")).open("x") as f,get_context("fork").Pool(args.workers) as pool:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("name,key,family,read,time,bar,check,status,mm".split(","))
        for result in pool.imap(audit,jobs):
            w.writerows(result)
    print(len(jobs),"races re-adjudicated")


if __name__=="__main__":
    main()
