"""Reconcile the released course tables. Never open a reset bank or a raw test."""
import csv
import json
from pathlib import Path
from statistics import fmean

from .safety import require, sha

HERE = Path(__file__).resolve().parents[1]
FILES = {
    "tier1/evidence/tables/scores.csv":"de6b92ab7c9278c48013906434a09de3653ea33cb787d23a90b23193c8c336b5",
    "tier1/evidence/tables/comparisons.csv":"1c69d9651684a862b0eeb1fc05a88b41e342c297aa0428cec736695cca0631f3",
    "tier1/evidence/tables/transfers.csv":"740e0b0f80bcb1deba70e16b2220fe56c9004af9d5429b52c25b3e8a835df816",
    "tier1/evidence/tables/challenges.csv":"6ccc1a755c8920710bd7f328e83f142af67c6efbe6de52f24342c21f7f2adada",
    "results/analysis/response_summary.csv":"f967d75cb211906394e635ef086213cc1344e784617b444c7e08e190ba947fff",
}
IMAGES = {"law_races":"9366e975b246c3572b728507ab9d2e51192eaadc4a1159f4478a7c26406755a6",
          "transfer_pairs":"b3fba7906d8d2ada1f74f98d9e618d017c98ebea55e89bbb3294399028519945"}


def historical():
    tables = {}
    for file, checksum in FILES.items():
        path = HERE/file
        require(sha(path)==checksum,"Historical evidence changed")
        with path.open(newline="") as stream:
            tables[path.stem]=list(csv.DictReader(stream))
    scores={(r["group"],r["arm"],r["block"],r["panel"]):r for r in tables["scores"]}
    result=[]
    def add(title, note, columns, rows, files, image=None, backup=False):
        refs=[f"{path} · {s}" for path,s in FILES.items() if Path(path).stem in files]
        result.append(dict(title=title, note=note, columns=columns, rows=rows, status="historical",
                           sources=refs, priority=7 if backup else 2, image=image, backup=backup))
    main, check=[],[]
    for body, seeds in (("Cat",("101","67112","67129")),("Biped",("86201","86202","86203"))):
        group=body.lower()+"-running"
        for panel, name, expected in [("earth","Earth",96),("altered","Three altered laws",288),
                                      ("dynamic","Five changing races",480)]:
            means=[]
            for arm in ("T1","T5","T6"):
                values=[scores[group,arm,k,panel] for k in seeds]
                require(all(int(x["n"])==expected for x in values),"Incomplete running cells")
                avg=fmean(float(x["metres"]) for x in values)
                require(abs(avg-float(scores[group,arm,"all",panel]["metres"]))<1e-5,"Seed mean")
                means.append(round(avg,2))
            main.append([body,name,*means])
        contrast=next(x for x in tables["comparisons"] if x["group"]==group and
                      x["contrast"]=="T6-T5/dynamic")
        deltas=json.loads(contrast["seeds"])
        require(len(deltas)==3 and abs(fmean(deltas)-float(contrast["effect"]))<1e-6,"Training pairs")
        check.append([body,*[round(d,2) for d in deltas],round(fmean(deltas),2),
                      " to ".join(f"{x:.2f}" for x in json.loads(contrast["interval95"]))])
    add("Which training transfers when physics changes?",
        "Mean metres in 20 seconds. Three paired training seeds per body, 96 starts per event. "
        "Static randomization helped on sustained altered laws. Switching practice did not reliably "
        "beat static practice on the five changing races. Cat distance can include inverted motion.",
        ["Body","Test","Earth T1","Static T5","Switches T6"],main,["scores"],"law_races")
    transfers=[]
    for group,athlete in (("biped-living","Spring"),("cat-living","Vault")):
        for change in ("height","spacing","both"):
            r=next(x for x in tables["transfers"] if x["group"]==group and x["arm"]=="parent"
                   and x["shift"]==change and x["block"]=="0")
            keep,lost,gain,neither=[int(r[k]) for k in ("preserved","lost","gained","neither")]
            require(keep+lost+gain+neither==96 and
                    int(scores[group,"parent","0","ordinary"]["finishes"])==keep+lost and
                    int(scores[group,"parent","0",change]["finishes"])==keep+gain,"Matched transfer counts")
            transfers.append([athlete,change,keep+lost,keep+gain,lost,gain,keep])
    add("Moving one bar changed Spring’s race",
        "96 matched starts per shift. Moving the middle bar by 50 cm cost Spring 23 net finishes. "
        "Vault’s height total stayed at 62, yet 46 outcomes flipped. These are two fixed specialists.",
        ["Athlete","Change","Familiar","Shifted","Lost","Gained","Both finished"],
        transfers,["scores","transfers"],"transfer_pairs")
    sensors=[]
    for source, name in (("flying/repeat/1152","Gauge"),("allowance/room0/1280","Leap")):
        r=next(x for x in tables["response_summary"] if x["source"]==source and x["label"]=="teach")
        require(int(r["n"])==100,"Sensor assay size")
        sensors.append([name,int(r["actual40"]),int(r["under40"])])
    add("What if the sensor says 12 cm?",
        "First-bar clearance on 100 starts per selected specialist. The obstacle stays at 40 cm. "
        "Only the reported height changes. This assay does not measure full-course completion.",
        ["Athlete","True 40 cm reading","False 12 cm reading"],sensors,["response_summary"])
    add("Did switching practice beat static practice?",
        "T6 minus T5, metres across five changing races. Seeds in release order. Both intervals include zero.",
        ["Body","Pair 1","Pair 2","Pair 3","Mean","95% interval"],check,
        ["comparisons"],backup=True)
    rows=[]
    for g,name in (("biped-living","Spring"),("cat-living","Vault")):
        src=[r for r in tables["challenges"] if r["group"]==g]
        require(len({r["block"] for r in src})==len(src)==3,"Opponent seeds")
        rows.append([name,*[round(100*fmean(float(r[k]) for r in src),2)
                            for k in ("random","fixed","reassigned","learned")]])
    add("Can a learned opponent choose harder layouts?",
        "Historical completion percentages. Three rival seeds per frozen athlete. "
        "These are matchup results, not evidence that training against a rival produces a better athlete.",
        ["Athlete","Random","Fixed","Reassigned","Learned"],rows,["challenges"],backup=True)
    return result
