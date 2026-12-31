"""Offline, separately published endpoint diagnostic. Never imports a selector."""
import csv
from html import escape
import json

from .endpoint_stats import ALL, CONFIGS, PAIRS, SCOPE, SEEDS, SPLITS, analyse
from .safety import digest, require, sha

INK, SECOND, BG, CARD, GRID = "#f1f6ff","#b2c7e0","#071422","#10253a","#29425b"
COLORS = ["#63d5fb","#ffcb6c","#65dfb0"]
LABELS = ("A   Original", "B   Re-evaluated","C   Retrained")
TITLES = {
    "completion": ("Legal finishes", "Completion (%)   ·   bars show scenario uncertainty, small dots show individual seeds"),
    "effects": ("What changed?", "Completion difference in percentage points   ·   coral indicates a loss, mint a gain"),
    "movement": ("Speed and reliability", "Mean speed on common A/B/C finishes (m/s)   ·   vertical axis shows all-attempt completion (%)"),
    "turnover": ("Gained and lost finishes", "Share of all starts (%)   ·   losses extend left and gains right, including offsetting changes"),
    "pace": ("Speed on matched finishes", "Speed change (%)   ·   dotted lines at ±3%, right column gives the smallest joint count of the three seeds"),
    "coverage": ("Which speed comparisons qualify?", "Joint finishes in seed order 209101, 209102, 209103   ·   each must reach 20. ABC requires all three athletes to finish")
}


def short(config):
    parent, bonus = config.split("-speed")
    return parent+"  "+bonus.split("-")[0]


def figures(out, caption, conditions, pairs, common, check, cutoff):
    from matplotlib import pyplot as plt
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap
    rows = [r for r in pairs if r['seed']==ALL]
    configs = [c for c in CONFIGS if c in {r['config'] for r in rows}]
    panels = list(zip([24]*3+[48]*3, list(SPLITS)*2))
    def lookup(table,name):
        return {(r["config"],r["distance"],r["tier"],r[name],r['seed']):r for r in table}
    c,p,z = lookup(conditions,"condition"),lookup(pairs,"contrast"),lookup(common,"contrast")
    top = max(1, max(abs(r["change_pp"]) for r in rows))
    extent = max([6]+[abs(r[k]) for r in rows for k in ("change_pct_lo","change_pct_hi","change_pct")
                      if r[k] is not None])*1.1
    scale = max(1,max(100*max(r["gained"],r["lost"])/r["attempts"] for r in rows))*1.1
    cmap = LinearSegmentedColormap.from_list("change", ["#ab4252", CARD, "#107468"])
    keys = [short(v) for v in configs]
    def dot(ax,x,y,lo,hi,color):
        if lo is not None:
            ax.plot([lo,hi],[y,y],color=color,linewidth=1.7,alpha=.84)
        ax.plot(x,y,"o",ms=5,color=color,zorder=5,mec=BG,mew=.6)
    style = {"figure.facecolor":BG, "axes.facecolor":CARD, "axes.edgecolor":CARD,
             "xtick.color":SECOND,"ytick.color":SECOND,"text.color":INK,"font.size":10,
             "svg.hashsalt":"final-endpoint","svg.fonttype":"none"}
    with mpl.rc_context(style):
        for key,(title,note) in TITLES.items():
            check()
            fig,axes = plt.subplots(2,3,figsize=(18,10.125))
            fig.subplots_adjust(left=.097,right=.977,top=.807,bottom=.105,wspace=.375,hspace=.385)
            fig.text(.038,.955,"THE IMPOSSIBLE OLYMPICS    /    BIPED HURDLES",color=COLORS[0],
                     fontsize=11,weight="bold")
            fig.text(.038,.897,title,fontsize=25,weight="bold")
            fig.text(.038,.858,note,fontsize=12,color=SECOND)
            if key not in ("effects","coverage"):
                legend = LABELS if key in ("completion","movement") else PAIRS
                for i,label in enumerate(legend):
                    fig.text(.612+i*.126,.906,label,color=COLORS[i],weight="bold",fontsize=12)
            fig.text(.038,.028,caption,fontsize=10,color=SECOND)
            fig.text(.977,.028,"Evidence cutoff "+cutoff,ha="right",fontsize=10,color=SECOND)
            if key=="movement":
                fig.text(.038,.063,"     ".join(f"{i+1}   {label}" for i,label in enumerate(keys)),
                         fontsize=10,color=INK)
            else:
                fig.text(.038,.060,"B−A  Evaluation change       C−B  Training and ancestry change       "
                         "C−A  Combined change       /       97.5% scenario intervals where shown",color=SECOND)
            for (distance,tier),ax in zip(panels,axes.flat,strict=True):
                check()
                ax.set_title(f"{distance} m    /    {tier.capitalize()}    ·    {SPLITS[tier]} starts per seed",
                             color=INK,weight="bold",loc="left",fontsize=11,pad=10)
                ax.tick_params(length=0,pad=6)
                ax.set_axisbelow(True)
                ax.grid(axis='x',color=GRID,linewidth=.7)
                ax.set_ylim(len(keys)-.5,-.5)
                ax.set_yticks(range(len(keys)),keys)
                if key=="completion":
                    ax.set_xlim(-2,102)
                    ax.set_xticks([0,25,50,75,100])
                if key in ("coverage","effects"):
                    cols = [*PAIRS,"ABC"] if key=="coverage" else PAIRS
                    ax.set_xlim(-.5,len(cols)-.5)
                    ax.set_xticks(range(len(cols)),cols)
                    ax.grid(False)
                if key=="turnover":
                    ax.set_xlim(-scale,scale)
                    ax.axvline(0,color=SECOND,lw=1)
                if key=="pace":
                    ax.set_xlim(-extent,extent)
                    ax.axvline(0,color=SECOND,lw=1)
                    for x in (-3,3):
                        ax.axvline(x,color=SECOND,ls=":",lw=1)
                if key=="movement":
                    ax.set_ylim(-2,102)
                    ax.set_yticks([0,25,50,75,100])
                    ax.grid(color=GRID,lw=.7)
                    endpoints=[]
                for pos,config in enumerate(configs):
                    tag = (config,distance,tier)
                    if key=="movement":
                        f,g = [z[tag+(k,ALL)] for k in PAIRS[:2]]
                        if not f["supported"]:
                            continue
                        xs = (f['earlier_mps'],f['later_mps'],g['later_mps'])
                        ys = [c[tag+(i,ALL)]['completion_pct'] for i in 'ABC']
                        ax.plot(xs,ys,lw=1,color=SECOND,alpha=.65)
                        for j,(x,y) in enumerate(zip(xs,ys,strict=True)):
                            ax.plot(x,y,("o","s","D")[j],color=COLORS[j],ms=6-j,zorder=3)
                            cond=c[tag+("ABC"[j],ALL)]
                            ax.plot([x,x],[cond["completion_pct_lo"],cond["completion_pct_hi"]],
                                    color=COLORS[j],lw=.65,alpha=.7)
                        endpoints.append((ys[-1],xs[-1],pos+1))
                        continue
                    for k,name in enumerate(PAIRS):
                        label = tag+(name,ALL)
                        r = p[label]
                        y = pos+(k-1)*.265
                        color = COLORS[k]
                        if key=="completion":
                            v = c[tag+("ABC"[k],ALL)]
                            dot(ax,v["completion_pct"],y,v["completion_pct_lo"],v["completion_pct_hi"],color)
                            ax.plot([c[tag+("ABC"[k],seed)]["completion_pct"] for seed in SEEDS],
                                    [y-.07,y,y+.07],".",color=INK,ms=3,zorder=7)
                        elif key=="effects":
                            value=r["change_pp"]
                            ax.add_patch(plt.Rectangle((k-.49,pos-.48),.98,.96,color=cmap(.5+.5*value/top)))
                            ax.text(k,pos,f"{value:+.1f}",ha="center",va="center")
                        elif key=="turnover":
                            for sign,field in ((1,"gained"),(-1,"lost")):
                                ax.barh(y,sign*100*r[field]/r["attempts"],height=.2,color=color,
                                        alpha=1. if sign>0 else .6)
                        elif key=="pace":
                            if r['supported']:
                                dot(ax,r["change_pct"],y,r["change_pct_lo"],r["change_pct_hi"],color)
                            else:
                                ax.text(0,y,"—",ha="center",va="center",color=SECOND)
                            ax.text(1.012,y,str(r['min_joint']),transform=ax.get_yaxis_transform(),
                                    fontsize=8,color=color,va="center")
                    if key=="coverage":
                        for col,contrast in enumerate((*PAIRS,"B-A")):
                            table = z if col==3 else p
                            values=[table[tag+(contrast,s)]["joint"] for s in SEEDS]
                            ax.add_patch(plt.Rectangle((col-.49,pos-.48),.98,.96,
                                         color="#106155" if min(values)>=20 else "#773745"))
                            ax.text(col,pos," / ".join(map(str,values)),ha="center",va="center",fontsize=9)
                if key=="movement":
                    if endpoints:
                        ax.margins(x=.16)
                        previous=-6
                        for i,(y,x,number) in enumerate(sorted(endpoints)):
                            previous=min(max(y,previous+6),100-6*(len(endpoints)-i-1))
                            ax.annotate(str(number),xy=(x,y),xytext=(ax.get_xlim()[1],previous),
                                        color=INK,fontsize=10,weight="bold",va="center",ha="center",
                                        arrowprops=dict(arrowstyle="-",lw=.65,color=SECOND,alpha=.7))
                    else:
                        ax.set_xticks([])
                        ax.text(.5,.5,"Insufficient common finishes",ha="center",transform=ax.transAxes,color=SECOND)
            for ext in ("png","svg"):
                check()
                path=out/f"{key}.{ext}"
                metadata={"Description":"Evidence cutoff "+cutoff}
                if ext=="svg":
                    metadata["Date"]=None
                fig.savefig(path,dpi=120,metadata=metadata)
                require(path.stat().st_size>4096, "Incomplete figure")
            plt.close(fig)

def _csv(out,name,rows,caption,cutoff):
    with (out/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["study","evidence_cutoff",*rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(study=caption,evidence_cutoff=cutoff,**row))


def table(title, rows, scope):
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v,float):
            return f"{v:+.2f}"
        return escape(str(v))
    lines=[]
    for r in rows:
        ids = (short(r['config']),r['seed'],r['distance'],r['tier'],r['contrast'])
        fields=['joint','min_joint','delta_mps','change_pct']
        if "change_pp" in r:
            fields = ['change_pp','gained','lost']+fields
        lines.append("<tr>"+"".join("<td>"+fmt(v)+"</td>" for v in (*ids,*(r[k] for k in fields)))+"</tr>")
    transition="<th>Δ pp<th>Gained<th>Lost" if "change_pp" in rows[0] else ""
    return f"""<details><summary>{title}</summary><div><table><caption>{scope}</caption>
<thead><tr><th>Config<th>Seed<th>m<th>Tier<th>Contrast{transition}<th>Joint<th>Minimum<th>Δ m/s<th>Δ %</tr></thead>
<tbody>{''.join(lines)}</tbody></table></div></details>"""


def dashboard(out,caption,pairs,common,stats,files,overrun):
    scope=escape(caption)
    combined=[r for r in pairs if r["seed"]==ALL]
    sections="".join(f'<figure><img loading="lazy" src="{k}.png" alt="{v[0]}"><figcaption>{scope} · '
                     f'<a href="{k}.svg">Vector figure</a></figcaption></figure>' for k,v in TITLES.items())
    notes=[]
    for target in PAIRS:
        rows=[r for r in combined if r['contrast']==target]
        wins=sum(r['gained']>r['lost'] for r in rows)
        ties=sum(r['gained']==r['lost'] for r in rows)
        notes.append(f'<article><b>{target}</b><strong>{wins} / {len(rows)}</strong>cells gained completion. '
                     f'{len(rows)-wins-ties} declined and {ties} tied. '
                     f'{sum(r["supported"] for r in rows)} support a paired speed estimate.</article>')
    links="".join(f'<a href="{k}.csv">{k.replace("-"," ").capitalize()}</a> ' for k in files)
    note = ("<p>One archived Mix2-C run (seed 209102, 48 m, key "
            +escape(str(overrun["key"]))+") recorded additional commands after its adjudicated fall. "
            "The archive preserves the overrun. The race still counts as a failure.</p>" if overrun else "")
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Final Robustness · Validation diagnostic</title>
<style>body{{font:17px/1.55 system-ui;margin:3% auto;width:94%;max-width:1480px;background:{BG};color:{INK}}}
p,figcaption,caption{{color:{SECOND};max-width:95ch}} a,b,summary{{color:{COLORS[0]}}} a{{margin-right:1em}}
h1{{font-size:clamp(32px,4vw,62px);line-height:1.08}} main{{display:flex;flex-wrap:wrap;gap:12px}}
article{{background:{CARD};padding:18px;flex:1 1 220px;border-radius:12px}}strong{{display:block;font-size:34px}}
figure{{margin:32px 0}}img{{width:100%}}summary{{cursor:pointer}}details{{margin:15px 0}}div{{overflow:auto;max-height:60vh}}
table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}}th,td{{text-align:right;padding:7px;border-bottom:1px solid {GRID}}}
th{{position:sticky;top:0;background:{CARD}}}</style>
<body><b>{scope}</b><h1>What changed after the correction?</h1>
<p>{stats["configurations"]} of 8 complete configurations · {stats["checkpoints"]} frozen endpoints per condition.
The summaries below count configuration, distance and difficulty cells. Each uses the same three training seeds.
The original validation courses informed selection. These results are descriptive and cannot establish independent superiority.</p>
<main>{''.join(notes)}</main>{note}
<p><b>A</b> retains original training and scoring. <b>B</b> applies corrected scoring to the same frozen athlete.
<b>C</b> combines corrected scoring and training, including rebuilt ancestors. B−A measures evaluation change.
C−B includes the training lineage and cannot isolate a single defect. C−A measures the total change.</p>
<p>Every contrast requires 20 joint finishes in each seed for a three-seed speed estimate.
A dash marks insufficient support. Speed on joint finishes can reflect a different subset of courses for each pair.
Only common A/B/C finishes permit decomposition. Absolute differences add and relative factors multiply.</p>
<p>The analysis uses 2,000 paired scenario resamples and 97.5% intervals. Intervals describe uncertainty across courses,
conditional on the three seeds. The reference margins of 5 percentage points in completion and 3% in speed do not confer promotion.
Missing interval endpoints indicate a draw with no paired denominator or insufficient support.</p>
{sections}<h2>Inspect the comparisons</h2>
{table("Equal-weight seed summaries",combined,scope)}
{table("Individual training seeds",[r for r in pairs if r["seed"]!=ALL],scope)}
{table("Common A/B/C finishes",common,scope)}
<h2>Evidence tables</h2>{links}<p>Speed is distance divided by legal finish time. The minimum is the smallest joint count among included seeds.
Change in seconds is later minus earlier, so negative is faster. Completion differences are in percentage points.
Conditional finishing speeds use each condition's own finishers. They are descriptive and do not replace the paired results.</p>
</body></html>"""
    (out/'index.html').write_text(html,encoding='utf-8')


def build(out,spec,cases,check,*,cutoff):
    """Write a verified standalone report into an empty private staging folder."""
    check()
    out.mkdir(parents=True,exist_ok=True)
    require(not out.is_symlink() and not any(out.iterdir()),"Use a fresh report directory")
    caption=f"{SCOPE} · {len(cases)//3}/8 configs · {spec['version']} · {str(spec['semantics'])[:12]}"
    conditions,pairs,common=analyse(spec,cases,check)
    seed=[v for v in pairs if v["seed"]!=ALL]
    aggregate=[v for v in pairs if v["seed"]==ALL]
    eligible=[{f:r[f] for f in ("config","distance","tier","seed","contrast","joint","min_joint","supported")}
              | {"common_joint":z['joint'],"common_min":z['min_joint'],"common_supported":z['supported']}
              for r,z in zip(pairs,common,strict=True)]
    require(len(seed)==18*len(cases)==3*len(aggregate),"Incomplete contrasts")
    summary=dict(evidence_cutoff=cutoff,configurations=len(cases)//3,checkpoints=len(cases),races=len(cases)*352,
                 matched_rows=len(cases)*352*3,cells=len(seed)//3,contrasts=len(seed),
                 eligibility={k:sum(r["supported"] for r in aggregate if r["contrast"]==k)
                              for k in PAIRS})
    summary["eligibility"]["ABC"]=sum(r["supported"] for r in common if r["contrast"]=="B-A" and r["seed"]==ALL)
    tables={"conditions":conditions,"by-seed":seed,"by-configuration":aggregate,"eligibility":eligible,
            "common-finishes":common}
    for name,rows in tables.items():
        check()
        _csv(out,name,rows,caption,cutoff)
    with (out/"races.csv").open("w",newline="",encoding="utf-8") as f:
        fields=("key","tier","start","physics","layout","dt","distance","repeats","commands",
                "finish","failure","prefix","time","elapsed","metres","peak")
        writer=csv.writer(f)
        writer.writerow(("study","evidence_cutoff","endpoint","condition",*fields))
        for key,arms in sorted(cases.items()):
            check()
            for arm in "ABC":
                for length in (24,48):
                    for r in arms[arm][length]:
                        writer.writerow((caption,cutoff,key,arm,*(r[k] for k in fields)))
    figures(out,caption,conditions,pairs,common,check,cutoff)
    dashboard(out,caption+" · Evidence cutoff "+cutoff,pairs,common,summary,[*tables,"races"],
              spec.get("historical_overrun"))
    report=dict(study=caption,registration=digest(spec),bootstrap=dict(draws=2000,seed=648,interval=0.975),
                verification="Matched transitions, speed counts, interval bounds and decomposition identities reconciled",
                **summary)
    (out/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    check()
    return dict(summary,files={p.name:sha(p) for p in sorted(out.iterdir())})
