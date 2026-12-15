"""Fast initial search by first physical hurdle. No weights updated."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from multiprocessing import get_context
from collections import defaultdict
import json
from practice import OUT,save
from probe import take
from measure import export,spec

def score(job):
    name,key,h=job
    r,*_=take(*spec("walk",name),key,("meter",h,h,False))
    return dict(source=name,**r)


def table(rows):
    heights=sorted({int(r['height_cm']) for r in rows})
    def numbers(group,h):
        a=[z for z in group if int(z['height_cm'])==h]
        n=sum(int(z['jump']) for z in a)
        c=sum(int(z['clean']) for z in a)
        f=sum(int(z['hit']) for z in a)
        return n,c,f
    paths=defaultdict(list)
    for r in rows:
        paths[r['source']].append(r)
    res=[]
    for name,group in paths.items():
        parts=[numbers(group,h) for h in heights]
        tag=" ".join(f"{n:2d}/{c:2d}/{f:2d}" for n,c,f in parts)
        score=sum((3*n+c)*h**2 for (n,c,_),h in zip(parts,heights))
        res.append((score,f"{name:<25} {tag}"))
    print("Jumps / clean / hits, per "+str(len(rows)//(len(paths)*len(heights)))+" starts")
    print(" "*25," ".join(f"{h:5} cm" for h in heights))
    for s,row in sorted(res,reverse=True):
        print(row)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("files",nargs="*")
    p.add_argument("--start",type=int,default=90101)
    p.add_argument("-n",type=int,default=5)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--heights",type=int,nargs="+",default=[12,20,26,32,40])
    a=p.parse_args()
    path=OUT/"selection"/a.folder
    if a.files:
        assert 90000<=a.start and a.start+a.n<=93000
        jobs=[(file,k,h) for file in a.files for k in range(a.start,a.start+a.n) for h in a.heights]
        path.mkdir(parents=True)
        save(path/"plan.json",dict(files=a.files,heights=a.heights,keys=list(range(a.start,a.start+a.n))))
        with get_context("fork").Pool(a.j) as pool:
            rows=list(pool.imap(score,jobs))
        export(path/"results.csv",rows)
    else:
        rows=list(csv.DictReader((path/"results.csv").open()))
    table(rows)
