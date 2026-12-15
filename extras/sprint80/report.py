"""Rebuild paired summaries and a compact finish-time matrix for independent analysis."""
from collections import Counter, defaultdict
import csv
from statistics import mean, stdev
from math import sqrt
from sprint80.analysis import ROOT, TRAIN, NEW, metrics, points, read


def rows(name):
    with (ROOT/(name+".csv")).open() as f:
        yield from csv.DictReader(f)


def estimate(values):
    m = mean(values)
    d = 2.365*stdev(values)/sqrt(len(values))
    return f"{100*m:.2f} [{100*(m-d):.2f}, {100*(m+d):.2f}]"


def extra():
    for file in ("screen-32","tune-32"):
        t = read(file)
        for arm in sorted({s.split("-")[0] for s in t if "-" in s}):
            values = [metrics(a,t,a.keys()) for s,a in t.items() if s.startswith(arm+"-")]
            print(file,arm,*(round(mean(v),4) for v in zip(*values)))
    by = defaultdict(list)
    for r in rows("transfer"):
        name = r["name"].split("/")[-2].split("-")[0] if "/" in r["name"] else r["name"]
        by[name,r["condition"]].append(int(r["time"]) if r["time"] else None)
    assert sum(map(len,by.values())) == 4760
    for key,v in sorted(by.items()):
        valid = list(filter(bool,v))
        print(*key,len(valid),len(v),round(mean(valid)/100,3) if valid else "-")
    counts = []
    for s in range(701,709):
        lists = []
        for p in sorted((ROOT/"confirm").glob(f"*-{s}")):
            seq = [(r["key"],r["family"]) for r in rows("confirm/"+p.name+"/episodes")]
            assert len(seq)==len(set(seq))
            counts.append(len(seq))
            lists.append(seq)
        assert len(lists)==6 and all(len(set(x))==1 for x in zip(*lists))
    print("episodes",sum(counts),min(counts),max(counts))


def versus(a,b,keys):
    wins = losses = ties = dq = 0
    for k in keys:
        x,y = a[k],b[k]
        if x==y:
            if x is None:
                dq += 1
            else:
                ties += 1
        elif points(x,y):
            wins += 1
        else:
            losses += 1
    return [(wins-losses)/len(keys),wins/len(keys),losses/len(keys),ties/len(keys),dq/len(keys)]


def confirm():
    t = read("confirm-64")
    keys = sorted(t["vault"])
    assert len(t)==56 and len(keys)==700 and len(set(f for k,f in keys))==7
    assert set(k for k,f in keys)==set(range(254000,254100))
    audit = Counter()
    conservative = {n:a.copy() for n,a in t.items()}
    for r in rows("confirm-64"):
        if not r["time"]:
            continue
        assert 0<int(r["check"])<=int(r["time"])<=3000 and r["jumps"]=="7"
        audit[r["audit"]] += 1
        n = r["name"].split("/")[1] if "/" in r["name"] else r["name"]
        if n=="vault" and r["read"]=="40":
            n += "40"
        k = int(r["key"]),r["family"]
        assert t[n][k]==int(r["time"])
        if r["audit"]!="separated":
            conservative[n][k] = None
    print("audit",audit)
    with (ROOT/"times.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["key","family",*sorted(t)])
        for k in keys:
            w.writerow([*k,*(t[n][k] for n in sorted(t))])
    with (ROOT/"summary.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["runner","family","legal","seconds_legal","by20","panel","transfer",
                    "outright","shared","both_dq","beats_all","strict_geometry",*TRAIN,*NEW])
        groups = defaultdict(list)
        for family in ["all",*sorted(set(f for k,f in keys))]:
            sub = [k for k in keys if family in ("all",k[1])]
            for n,a in sorted(t.items()):
                v = metrics(a,t,sub)
                rivals = [versus(a,t[b],sub) for b in TRAIN+NEW]
                side = [mean(r[i] for r in rivals[:4]) for i in (1,3,4)]
                assert abs(side[0]+side[1]-v[3])<1e-10
                field = mean(all(points(a[k],t[b][k]) for b in TRAIN) for k in sub)
                check = metrics(conservative[n],conservative,sub)[3]
                data = [*v,*side,field,check,*(r[1]+r[3] for r in rivals)]
                w.writerow([n,family,*(round(x,7) if i!=1 or v[0] else "" for i,x in enumerate(data))])
                groups[n.rsplit("-",1)[0],family].append(data)
            if family=="all":
                for (n,fam),v in sorted(groups.items()):
                    print(n,*(round(mean(c),4) for c in zip(*v)))
            for a,b in [("win-true","fast-true"),("win-true","safe-true"),("fast-true","fast-range")]:
                if a=="win-true" and family!="all":
                    continue
                diffs = [[x-y for x,y in zip(i,j)] for i,j in zip(groups[a,family],groups[b,family])]
                head = [versus(t[f"{a}-{s}"],t[f"{b}-{s}"],sub) for s in range(701,709)]
                print(family,a,b,*(estimate([v[i] for v in diffs]) for i in (0,3,4)),
                      estimate([v[0] for v in head]),*(round(mean(c),4) for c in list(zip(*head))[1:]))


if __name__=="__main__":
    extra()
    confirm()
