"""Compact development-only result inventory, never opens a comparison set."""
import csv,json,sys
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parents[1]/"results"
for name in sys.argv[1:]:
    print(name)
    for d in sorted((root/name).glob("*/")):
        if not (d/"config.json").exists():
            continue
        cfg=json.loads((d/"config.json").read_text())["cfg"]
        typ=cfg["task"]
        rows=list(csv.DictReader((d/"progress.csv").open()))
        if not rows:
            continue
        progress=rows[-1]
        screen=list(csv.DictReader((d/"screen.csv").open()))
        values=[]
        for k in dict.fromkeys(z["round"] for z in screen):
            trials=[r for r in screen if r["round"]==k]
            if not trials:
                continue
            a,b,c,f=[mean(float(r[key]) for r in trials) for key in ("metres","seconds","clean","finish")]
            cut="".join("+" if int(r["finish"]) else "-" for r in trials)
            score=a if typ=="pool" else f*20+b if typ=="physics" else c*100+a*.05+b*.1
            line=f"{a:.2f}m" if typ=="pool" else f"{cut} {b:.1f}s {a:.1f}m" if typ=="physics" else f"{c:.2f}c {a:.1f}m {b:.1f}s"
            values.append((score,f"{int(k):4} {line}"))
        remain=(cfg["rounds"]-int(progress["round"]))*float(progress["wall"])/int(progress["round"])/60
        status="done" if (d/"done.json").exists() else f"{int(progress['round']):4} ~{remain:2.0f}m"
        final=values[-1][1] if values else "no screen"
        best=max(values)[1] if values else ""
        print(f"{d.name:12} {status:11} {final:27} best  {best}" + (f" | clears {progress['clean']}/{int(progress['clean'])+int(progress['hits'])}" if "clean" in progress else ""))

