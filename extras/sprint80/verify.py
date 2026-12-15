"""Check cached outcomes, assignment, progress and profiles against original logs."""
from collections import defaultdict
from statistics import mean
import json
from sprint80.report import rows, ROOT
from sprint80.race import sha, BANK
from sprint80.learn import opposition


def verify():
    by = defaultdict(set)
    trials = {}
    for r in rows("probes"):
        k = int(r["key"]), int(r["bar"])
        by[k].add(r["prefix"])
        trials[k,int(r["height"]),int(r["read"]),int(r["ghost"])] = r
    assert len(by)==80 and all(len(x)==1 for x in by.values()) and len(trials)==840
    for b in (1,3):
        for h in (12,26,40):
            pairs = []
            for key in range(253000,253040):
                a,c = [trials[(key,b),h,j,0] for j in (h,40)]
                if all(int(x["jump"]) and int(x["exit"])>0 for x in (a,c)):
                    assert a["entry"]==c["entry"]
                    pairs.append([(int(c["exit"])-int(a["exit"]))/100,
                                  float(c["flight"])-float(a["flight"]),
                                  float(c["peak"])-float(a["peak"])])
            print(b,h,len(pairs),*(round(mean(v),5) for v in zip(*pairs)))
    pool = opposition(ROOT/"pool.csv")
    total = races = 0
    kl, clip, std = [],[],[]
    for phase in ("screen","tune","confirm"):
        for p in sorted((ROOT/phase).glob("*/settings.json")):
            cfg = json.loads(p.read_text())
            assert cfg["parent"]==BANK["vault"]["sha"] and cfg["panel"]==sha(ROOT/"pool.csv")
            assert cfg.get("neutral",False)==(phase=="confirm")
            name = phase+"/"+p.parent.name
            progress = list(rows(name+"/progress"))
            assert len(progress)==cfg["rounds"]
            total += int(progress[-1]["steps"])
            if phase=="confirm":
                kl.extend(float(r["approx_kl"]) for r in progress)
                clip.extend(float(r["clip_fraction"]) for r in progress)
                std.append(float(progress[-1]["std"]))
            for r in rows(name+"/episodes"):
                t = int(r["time"] or 9999)
                rivals = pool[int(r["key"]),r["family"]]
                wins = sum(t<=3000 and t<=(u or 9999) for u in rivals)
                assert float(r["win"])==wins/4
                races += 1
    print(total,races,mean(kl),mean(clip),min(std),max(std))
    assert total==3801088


if __name__=="__main__":
    verify()
