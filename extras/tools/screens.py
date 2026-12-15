"""Recover exploratory screens without treating reused courses as independent data.

Writes no model or shortlist. Retain one line for each setting and source
file, even if the same start appears in another file. Inspect before selection.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from findings import avg, rows, split
from measure import export
from practice import OUT, ROOT, save, sha

TARGET = OUT / "checks/screens"
HIGH = ("cat", "walk")


def read(p):
    return json.loads(p.read_text())


def races(records, keys):
    for (task, label, source, event, level), part in split(
            records, "task", "label", "source", "event", "level").items():
        assert sorted(int(r["key"]) for r in part) == keys
        if task in HIGH and level != "high":
            continue
        assert task in (*HIGH, "physics")
        fields = dict(task=task, role="race" if task in HIGH else event,
                      source=source, label=label, level=level, n=len(part),
                      finishes=sum(int(r["finish"]) for r in part),
                      distance_m=avg(part,"metres"))
        if task in HIGH:
            fields.update(jumps=avg(part,"jumps"), clean=avg(part,"clean"),
                          hits=avg(part,"hits"), perfect=sum(int(r["all_jumps"]) for r in part))
        elif part[0].get("goal",""):
            fields.update(strict=sum(int(r["goal"]) for r in part))
        yield fields


def cues(records, keys):
    for (task, label, source), part in split(records,"task","label","source").items():
        by = split(part,"key")
        assert sorted(int(k) for k, in by)==keys
        demos = good = truthful = low = rising = 0
        gaps = []
        for same in by.values():
            b = {r["branch"]:r for r in same}
            assert len(same)==len(b)==10 and len({r["pre"] for r in same})==1
            real = sum(int(b[k]["jump"]) for k in ("low","mid","high"))
            good += real
            truthful += int(b["high"]["jump"])
            low += int(b["under"]["jump"])
            marks = [b[k] for k in ("mark12","mark26","mark40")]
            z = [float(r["peak_gap"])*100 for r in marks]
            gaps.append(z[-1]-z[0])
            up = (z[2]-z[1]>=1 and z[1]-z[0]>=1)
            rising += int(up)
            demos += int(up and real==3 and all(int(r["crossed"]) for r in marks))
        yield dict(task=task,role="teach",source=source,label=label,n=len(by),
                   demos=demos, three_heights=good, actual40=truthful, under40=low,
                   rising=rising, difference_cm=mean(gaps))


def recover():
    data, files = [], {}
    for done in sorted((OUT/"selection").glob("*/done.json")):
        folder = done.parent
        if not folder.name.startswith(("cat", "walk", "phys", "cues")):
            continue
        plan = read(folder/"plan.json")
        keys = plan["keys"]
        assert all(91001<=i<=92048 for i in keys) and keys==sorted(set(keys))
        if folder.name.startswith("cues"):
            if plan["fast"] or plan.get("gate",0)!=0:
                continue
            name, digest, calc = "branches.csv", "raw", cues
            scope = "complete" if plan["complete"] else "up to 2.4 s after reveal"
        else:
            name, digest, calc = "starts.csv", "starts", races
            scope = f'{plan["seconds"]} s'
        fp = folder/name
        h = sha(fp)
        assert h==read(done)[digest], fp
        files[folder.name]=h
        for r in calc(rows(fp),keys):
            assert not r["source"].startswith("quiet/")
            data.append(dict(screen=folder.name,first=keys[0],last=keys[-1],window=scope,**r))
    return data, files


def audit_candidates(data, plan):
    wanted = {(task,role,s) for task in HIGH for role,ll in plan[task].items() for s in ll}
    world = plan["physics"]
    for role,ll in world.items():
        for s in ll:
            for event in ("earth","moon","ice","leg","mix") if role=="common" else [role]:
                wanted.add(("physics",event,s))
    seen={(r["task"],r["role"],r["source"]) for r in data}
    missing = sorted(wanted-seen)
    if missing:
        raise ValueError(f"Missing development evidence for {missing}")
    print("Found earlier screens for all", len(wanted), "unique task, role and source entries.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=TARGET)
    p.add_argument("--candidates",type=Path,default=ROOT/"design/shortlist.json")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    data, files = recover()
    print("Read",len(data),"summaries from",len(files),"completed screens")
    if a.candidates.is_file():
        audit_candidates(data, read(a.candidates))
    dest=a.out/"summary.csv"
    info=a.out/"manifest.json"
    if a.check:
        assert read(info)==dict(source=files,sha256=sha(dest))
        saved=rows(dest)
        assert saved==[{k:str(r.get(k,"")) for k in saved[0]} for r in data]
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        export(dest,data)
        save(info,dict(source=files,sha256=sha(dest)))


if __name__=="__main__":
    main()
