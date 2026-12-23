"""Additional released pilot actors and living checkpoint lineage of Leap."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from athlete_audit import benchmark as b


def entries():
    ext=b.EXTRAS
    records=[]
    def add(name,body,path,schema,recipe=None,lifetime=None):
        records.append(dict(name=name,body=body,path=str(path.relative_to(b.ROOT)),
                            schema=schema, recipe=recipe or {}, checksum=b.sha(path),
                            source=name,group="supplement",lifetime=lifetime,view=""))
    for name in ("Atlas","Jolt","earth101","earth102"):
        add("12.8s "+name,"cat",b.ROOT/"runs"/name/"512.pt","tier1")
    for name in ("Atlas","Blitz","Jolt"):
        add("20s pilot "+name,"cat",ext.parent/"finals/live/development20"/name/"512.pt","tier1")
    for name in ("alternating","upright"):
        add("Biped reference "+name,"biped",ext/"live/reference"/(name+".pt"),"raw-biped")
    for n in ("walker1","walker3"):
        parent=ext.parent/"finals/live/development20"/n
        sel=b.read(parent/"selection.json")
        for age in sorted({sel["chosen"]["round"],sel["final"]["round"]}):
            add(n+" "+str(age),"biped",parent/(str(age)+".pt"),"raw-biped",lifetime=2048*age)
    add("Walker raw pilot","biped",ext/"live/runners/walker2d/final.pt","raw-biped",lifetime=1048576)
    for label in ("horizon/fast","allowance/room0","cadence/long"):
        parent=b.ARCHIVE/label
        cfg=b.read(parent/"config.json")["cfg"]
        for p in sorted(parent.glob("[0-9]*.pt"),key=lambda x:int(x.stem)):
            add(label+"/"+p.stem,"biped",p,"legacy",cfg)
    return records


def repair(folder,workers):
    reg=b.read(folder/"historical-supplement-registration.json")
    updated=entries()
    corrections={}
    for i,r in enumerate(reg["records"]):
        if Path(r["path"]).parent.name!="reference":
            continue
        assert updated[i]["checksum"]==r["checksum"]
        corrections[i]=updated[i]
    dst=folder/"supplement-corrections"
    dst.mkdir()
    b.put(dst/"registration.json",corrections)
    jobs=[(i,r,b.DISCOVERY,("earth","moon_ice"),("ordinary","both"),{})
          for i,r in corrections.items()]
    with ProcessPoolExecutor(workers) as pool:
        for i,out in pool.map(b.guarded,jobs):
            b.put(dst/f"{i:04}.json",out)
            assert "error" not in out,out.get("error")


def main(folder,workers):
    records=entries()
    # Do not rerun an identical packed network or infer equivalence merely
    # from the nickname. The duplicate count is kept with the registration.
    old=b.read(folder/"registration.json")["records"]
    by_file={r["checksum"] for r in old}
    jobs=[(i,e,b.DISCOVERY,("earth","moon_ice"),("ordinary","both"),{})
          for i,e in enumerate(records) if e["checksum"] not in by_file]
    b.put(folder/"historical-supplement-registration.json",dict(records=records,
          keys=b.DISCOVERY,already_present=[i for i,r in enumerate(records) if r["checksum"] in by_file]))
    d=folder/"supplement"
    d.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        for index,out in pool.map(b.guarded,jobs):
            b.put(d/f"{index:04}.json",out)
            if "error" in out:
                print(index,out["error"].splitlines()[-1],flush=True)
    print("Supplement completed",len(jobs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--repair",action="store_true")
    a=p.parse_args()
    (repair if a.repair else main)(a.folder,a.workers)
