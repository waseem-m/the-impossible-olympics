"""Render stable checkpoint leaderboards using fixed, named evaluation metrics."""
import argparse
from pathlib import Path
from statistics import fmean

from athlete_audit.benchmark import OUTCOMES, PANELS
from athlete_audit.report import paired, ranks, receipt


def format_row(i, group, names, r, mode):
    rows=[x for name in names for x in r[i][name].values()]
    distance=fmean(x["metres"] for x in rows)
    if mode=="running":
        left=sum(x["survive"] for x in rows)
        secondary=f"{left}/{len(rows)} completed"
        primary=f"{distance:.2f} m"
    else:
        valid=[x["time"] for x in rows if x["legal"]]
        time=f"{fmean(valid):.2f} s among legal finishers" if valid else "–"
        primary=f"{len(valid)}/{len(rows)} legal"
        secondary=f"{time}, {fmean(x['prefix'] for x in rows):.2f} bars cleared"
    life=group["lifetime"]
    return (f"| {i} | `{group['name']}` | {primary} | {secondary} | "
            + (f"{int(life):,}" if life else "see roster")
            + " |")


def leaders(folder, file):
    records, results, costs, errors = receipt(folder,"confirm")
    intro = "# Common benchmark leaderboards\n\n"
    intro += f"Confirmed {len(results)} frozen configurations on 96 fresh starts per event. "
    intro += "Ranking is within each body and confirmation shortlist. Running ranks by mean displacement including early stops. "
    intro += "Hurdles rank by legal finishes across the named panels, then conditional finish time and clears. "
    intro += "Each row is an individual checkpoint with its deployment interface. Brackets give descriptive paired 95% intervals over physical starts.\n\n"
    categories=[
        ("Earth running",("earth",),"metres"),
        ("Running under five changing schedules",OUTCOMES[4:],"metres"),
        ("Running under full-duration altered physics",OUTCOMES[1:4],"metres"),
        ("Familiar hurdles",("ordinary",),"legal"),
        ("Hurdles with combined changes",("both",),"legal"),
        ("Hurdles across all four panels",PANELS,"legal"),
    ]
    with file.open("x") as f:
        f.write(intro)
        for body in ("cat","biped"):
            f.write("## "+body.capitalize()+"\n\n")
            for title, names, metric in categories:
                f.write("### "+title+"\n\n")
                f.write("| ID | Checkpoint | Score | Secondary measure | Cumulative decisions |\n"
                        "| ---: | --- | ---: | --- | ---: |\n")
                shown=set()
                leaders=[]
                for i in ranks(records,results,names,metric,body):
                    h=records[i]["checksum"]
                    if h in shown:
                        continue
                    shown.add(h)
                    leaders.append(i)
                    f.write(format_row(i,records[i],names,results,"running" if metric=="metres" else "hurdles")+"\n")
                    if len(shown)==3:
                        break
                f.write("\n")
                if len(leaders)>=2:
                    hi,lo=leaders[:2]
                    def pooled(i):
                        return {k: {"score":fmean(results[i][ev][k][metric] for ev in names)}
                                for k in results[i][names[0]]}
                    delta,(low,high)=paired(pooled(lo),pooled(hi),"score")
                    scale,unit=(1,"m") if metric=="metres" else (100,"percentage points")
                    f.write(f"First minus second on paired starts is {scale*delta:+.2f} {unit} "
                            f"[{scale*low:+.2f}, {scale*high:+.2f}].\n\n")
                    if metric=="legal":
                        wins=tied=losses=neither=0
                        for ev in names:
                            for k,a in results[hi][ev].items():
                                b=results[lo][ev][k]
                                x,y=a["time"],b["time"]
                                if x is None and y is None:
                                    neither+=1
                                elif y is None or (x is not None and x<y):
                                    wins+=1
                                elif x is None or y<x:
                                    losses+=1
                                else:
                                    tied+=1
                        f.write(f"Head to head, the first entry won {wins}, lost {losses}, "
                                f"and tied for first {tied} times. Neither qualified on {neither} starts.\n\n")
        f.write("[All rates and per-event rows](evidence/confirm-leaderboard.csv) · "
                "[Screening and scope](PROTOCOL.md)\n")
        if errors:
            f.write(f"\nSee the exclusion table for {len(errors)} failed compatibility checks.\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("file",type=Path)
    args=p.parse_args()
    leaders(args.folder,args.file)
