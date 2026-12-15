"""2-D replay map. Prefixes, contact outcomes and data hashes for every cell."""
import csv
import json
from argparse import ArgumentParser
from practice import OUT,ROOT,sha
from measure import spec
from running import course
from tools.lab_export import render,TARGET
from tools.positions import XS,POLICIES,DEST,audit

EXAMPLES={"cat":81001,"biped":81001,"seven":90102}
LABELS={"cat":"Cat  ·  Height practice","biped":"Biped  ·  Height practice","seven":"Biped  ·  Seven-jump example"}
INDEX=ROOT/"player"/"placements.js"


def tags():
    for label,key in EXAMPLES.items():
        task,name=POLICIES[label]
        for x in XS:
            if label=="cat" and x==course(key,20,"varied")[0][0]:
                tag="cat-gauge-81001"
            else:
                tag=f"place-{label}-{key}-{int(x*10)}"
            yield label,key,task,name,x,tag


def check(label,job,table):
    key,task,name,x,tag=job
    folder=OUT/"examples"/tag
    script=TARGET/(tag+".js")
    plan=json.loads((folder/"plan.json").read_text())
    done=json.loads((folder/"done.json").read_text())
    assert plan["cm"]==list(range(10,43)) and plan["key"]==key and plan["source"]==name
    assert plan["task"]==task and plan["sha256"]==sha(spec(task,name)[0])
    assert done["rows"]==66 and done["audit"]==sha(folder/"audit.csv") and done["data"]==sha(script)
    with (folder/"audit.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert {(r["branch"],int(r["height_cm"])) for r in rows}=={(b,i) for b in ("true","low") for i in plan["cm"]}
    assert len(rows)==66 and len(set(r["pre"] for r in rows))==1
    assert all(float(r["bar"])==x and int(r["key"])==key and int(r["collision"]) and int(r["complete"]) for r in rows)
    assert len({r["digest"] for r in rows if int(r["height_cm"])==12})==1
    for r in rows:
        assert int(r["reading_cm"])==(int(r["height_cm"]) if r["branch"]=="true" else 12)
        if int(r["jump"]):
            assert int(r["stable"]) and not int(r["hit"]) and int(r["clean"]) and float(r["closest_m"])>=-1e-8
    values=[r for r in table if r["label"]==label and float(r["x"])==x]
    assert len(values)==1 and int(values[0]["n"])==24
    d={k:int(values[0][k]) for k in ("low","mid","high","under")}
    def flags(branch):
        return "".join("J" if int(r["jump"]) else "H" if int(r["hit"]) else "O"
                       for r in sorted(rows,key=lambda r:int(r["height_cm"])) if r["branch"]==branch)
    return dict(x=x,tag=tag,true=flags("true"),low=flags("low"),rates=d)


def build():
    audit(DEST)
    with (DEST/"table.csv").open() as f:
        table=list(csv.DictReader(f))
    index={}
    for label,key,task,name,x,tag in tags():
        item=index.setdefault(label,dict(task=task,source=name,key=key,title=LABELS[label],
                normal=course(key,20,"varied")[0][0],places=[]))
        item["places"].append(check(label,(key,task,name,x,tag),table))
    code="window.PLACEMENTS="+json.dumps(index,separators=(",",":"))+";\n"
    if INDEX.exists():
        assert INDEX.read_text()==code
    else:
        with INDEX.open("x") as f:
            f.write(code)
    print("27 placements / 891 height settings / 1782 real trajectories verified")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if not args.check:
        for label,key,task,name,x,tag in tags():
            if not (OUT/"examples"/tag/"done.json").exists():
                render(task,name,key,tag,workers=args.j,first_x=x)
    build()
