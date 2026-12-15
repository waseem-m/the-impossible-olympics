"""Reconstruct outcomes from the saved rows, always reducing within training seed first."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import csv

import numpy as np
from batch import records, read, jobs, location, verify_trials, score, write_json
from protocol import ROOT, SEEDS, CAMPS, DATA, METHODS, starts, courses, MEDLEYS, check, digest
from crossed import CUTS
from evaluate import effects, require_close, asymmetric
from rules import rank, award

TABLES=ROOT/"generated"/"tables"
SUMMARY_KEYS="Atlas Jolt Blitz P reverse W G T TE TX C S I CE SE CX SX medley".split()
DETAIL_KEYS="AA AJ JA JJ C S I T fixed changing on_A on_J".split()
EVENTS={1:"Moon",2:"Butter",3:"Sleepy",0:"All"}


def table(label,rows):
    TABLES.mkdir(exist_ok=True,parents=True)
    with (TABLES/(label+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return rows


def avg(data,key):
    return float(np.mean([float(r[key]) for r in data]))


def group(data,*columns):
    out=defaultdict(list)
    for row in data:
        out[tuple(row[k] for k in columns)].append(row)
    return out


def reduce_rows(data,col,metrics):
    return [dict(zip(col,key),**{m:avg(part,m) for m in metrics})
            for key,part in group(data,*col).items()]


def unique(data,*columns):
    g=group(data,*columns)
    assert all(len(sub)==1 for sub in g.values())
    return {k:v[0] for k,v in g.items()}


def spread(values):
    v=np.asarray(values,dtype=float)
    assert len(v)>=2 and np.isfinite(v).all()
    loo=(v.sum()-v)/(len(v)-1)
    return dict(n=len(v),mean=v.mean(),median=np.median(v),sd=v.std(ddof=1),min=v.min(),max=v.max(),
                positive=(v>0).sum(),negative=(v<0).sum(),zero=(v==0).sum(),above_one=(v>1).sum(),
                below_minus_one=(v< -1).sum(),loo_min=loo.min(),loo_max=loo.max())


def profile(data,col,metrics):
    out=[]
    for key,part in group(data,*col).items():
        assert len(set(r["seed"] for r in part))==len(part)
        for metric in metrics:
            out.append(dict(zip(col,key),metric=metric,**spread([r[metric] for r in part])))
    return out


def one_seed(seed,bank,folder,*,pair_only=False):
    """Independent row-based reconstruction including changed versus unchanged subtraction."""
    report=read(folder/"verified.json")
    for name,h in report["hashes"].items():
        assert digest(folder/name)==h
    camps=CAMPS[1:] if pair_only else CAMPS
    n_races=20 if pair_only else 48
    rr=records(folder/"races.csv")
    bb=records(folder/"forks.csv")
    dd=records(folder/"effects.csv")
    assert (len(rr),len(bb),len(dd))==(len(bank)*n_races,len(bank)*48,len(bank)*30)
    assert all(int(r["seed"])==seed for r in rr+bb+dd)
    for r in rr+bb:
        require_close(float(r["post"])-float(r["end_change"]),float(r["recovery"]))
    for r in rr:
        require_close(float(r["return_m"]),float(r["finish"]))
    rix=unique(rr,"start","track","camp")
    bix=unique(bb,"start","x","u","donor","controller","change")
    dix=unique(dd,"start","x","origin","cut")
    rows=[]
    meets=[]
    cells=[]
    for sid,a,b in bank:
        s=str(sid)
        for name,tape in courses(a,b,medleys=not pair_only):
            for camp in [key[0] for key in camps]:
                r=rix[s,name,camp]
                assert (int(r["a"]),int(r["b"]))==((64,192) if len(name)==4 else (a,b))
        def race(key,c,cut="finish"):
            return float(rix[s,key,c][cut])
        def gap(key,cut="finish"):
            return race(key,"J",cut)-race(key,"A",cut)
        for i,j in (() if pair_only else MEDLEYS):
            scripts=["000","010","020","030",f"0{i}{j}0"]
            matrix=np.array([[race(track,c) for c in "BAJ"] for track in scripts])
            points=np.sum([award(t) for t in matrix],axis=0)
            places=rank(points)
            assert sum(points)==30
            for n,c in enumerate(CAMPS):
                meets.append(dict(seed=seed,start=sid,order=scripts[-1],camp=c,points=points[n],
                                  place=places[n],gold=int(places[n]==1),
                                  solo=int(places[n]==1 and sum(places==1)==1),
                                  medley_m=matrix[-1,n]))
        for x in ("1","2","3"):
            for u in ("0",x):
                v=x if u=="0" else "0"
                for d,c in product("AJ",repeat=2):
                    stay,change=[bix[s,x,u,d,c,z] for z in "01"]
                    assert stay["snapshot"]==change["snapshot"] and stay["v"]==change["v"]==v
                    assert stay["donor_hash"]==rix[s,u*3,d]["weights"]
                    assert stay["controller_hash"]==rix[s,u*3,c]["weights"]
                    cells.append(dict(seed=seed,start=sid,event=EVENTS[int(x)],direction="Earth" if u=="0" else "other",
                              donor=d,controller=c,stay=float(stay["finish"]),change=float(change["finish"]),
                              difference=float(change["finish"])-float(stay["finish"]),
                              **{k:float(stay[k]) for k in ("speed","pitch","ground","rear","front")}))
                for cut in CUTS:
                    f={d+c:float(bix[s,x,u,d,c,"1"][cut])-float(bix[s,x,u,d,c,"0"][cut])
                       for d,c in product("AJ",repeat=2)}
                    # Independent expression using row and column means.
                    c=(f["JJ"]+f["AJ"]-f["AA"]-f["JA"])/2
                    st=(f["JA"]+f["JJ"]-f["AA"]-f["AJ"])/2
                    interaction=f["JJ"]+f["AA"]-f["AJ"]-f["JA"]
                    fixed=gap(u*3,cut)
                    changing=gap(u+v+u,cut)
                    require_close([changing-fixed,c+st],[f["JJ"]-f["AA"]]*2)
                    vals=dict(**f,C=c,S=st,I=interaction,T=c+st,fixed=fixed,changing=changing,
                              on_A=f["AJ"]-f["AA"],on_J=f["JJ"]-f["JA"])
                    for k,value in vals.items():
                        require_close(float(dix[s,x,u,cut][k]),value)
                        if cut=="recovery":
                            require_close(float(dix[s,x,u,"post"][k])-float(dix[s,x,u,"end_change"][k]),value)
            for cut in CUTS:
                E=dix[s,x,"0",cut]
                X=dix[s,x,x,cut]
                P=gap("0"+x+"0",cut)
                R=gap(x+"0"+x,cut)
                W=(P+R)/2
                G=(gap("000",cut)+gap(x*3,cut))/2
                CE,SE,CX,SX=map(float,(E["C"],E["S"],X["C"],X["S"]))
                TE=P-gap("000",cut)
                TX=R-gap(x*3,cut)
                C,S=(CE+CX)/2,(SE+SX)/2
                require_close([P,R,W-G,W-G],[gap("000",cut)+CE+SE,gap(x*3,cut)+CX+SX,C+S,(TE+TX)/2])
                rows.append(dict(seed=seed,start=sid,event=EVENTS[int(x)],cut=cut,
                         **{camp:race("0"+x+"0",camp[0],cut) for camp in camps},
                         P=P,reverse=R,W=W,G=G,T=W-G,TE=TE,TX=TX,C=C,S=S,
                         I=(float(E["I"])+float(X["I"]))/2,CE=CE,SE=SE,CX=CX,SX=SX,
                         medley=np.mean([gap(f"0{x}{j}0",cut) for j in ("1","2","3") if x!=j]) if cut=="finish" and not pair_only else None))
    return rows,meets,cells,rr,dd


def study():
    check()
    asymmetric()
    stats,meets,cells,races,details=[],[],[],[],[]
    for seed in SEEDS["study"]:
        outputs=one_seed(seed,starts("study"),DATA/"analysis"/str(seed))
        for acc,part in zip([stats,meets,cells,races,details],outputs):
            acc.extend(part)
    table("blocks",stats)
    table("meets",meets)
    table("handoffs",cells)
    # Medleys have different clock cuts. Only their finish is comparable.
    metrics=SUMMARY_KEYS[:-1]
    a=reduce_rows(stats,["seed","event","cut"],metrics)
    b=reduce_rows([dict(r,event="All") for r in stats],["seed","event","cut"],metrics)
    assert len(a+b)==len(SEEDS["study"])*20
    table("seed_event",a+b)
    table("contrasts",profile(a+b,["event","cut"],metrics))
    final=table("paired", [r for r in b if r["cut"]=="finish"])
    table("sensitivity",[dict(omitted=row["seed"],**{k:avg([r for r in final if r!=row],k) for k in metrics}) for row in final])
    report=table("headline",profile(final,[],metrics))
    cells2=cells+[dict(row,event="All") for row in cells]
    fields=["stay","change","difference","speed","pitch","ground","rear","front"]
    cr=reduce_rows(cells2,["seed","event","direction","donor","controller"],fields)
    table("cells_seed",cr)
    table("cells",reduce_rows(cr,["event","direction","donor","controller"],fields))
    table("medals",reduce_rows(reduce_rows(meets,["camp","seed"],["points","place","gold","solo","medley_m"]),
                               ["camp"],["points","place","gold","solo","medley_m"]))
    dist=reduce_rows(races,["camp","seed","track"],["finish","air_s","drag_s","inverted_s","bounded","rear","front"])
    table("race_seed",dist)
    table("races",reduce_rows(dist,["camp","track"],["finish","air_s","drag_s","inverted_s","bounded","rear","front"]))
    det=[]
    for r in details:
        for event in ("All",EVENTS[int(r["x"])]):
            det.append(dict(r,event=event,direction="Earth" if r["origin"]=="0" else "other"))
    per=table("directions_seed",reduce_rows(det,["seed","event","direction","cut"],DETAIL_KEYS))
    table("directions",reduce_rows(per,["event","direction","cut"],DETAIL_KEYS))
    for r in report:
        print(f'{r["metric"]:>9} {r["mean"]:+7.3f}  ({r["min"]:+7.3f}, {r["max"]:+7.3f})  {r["positive"]}/8 > 0')


def train_report(phase):
    tasks=list(jobs(phase))
    verify_trials(phase,tasks)
    output=[]
    for j in tasks:
        d=j["path"]
        data=records(d/"metrics.csv")
        done=read(d/"done.json")
        assert [int(s["round"]) for s in data]==list(range(done["offset"]+1,j["until"]+1))
        is_ppo=j["method"]=="PPO"
        last=data[-32:]
        def sat(rows):
            return float(np.mean([avg(rows,f"s{i}") for i in range(6)]))
        counts={w:sum(int(r[w]) for r in data) for w in "EMBS"}
        assert sum(counts.values())==len(data)*1536
        assert counts["E"]==(1536 if j["camp"]=="Blitz" else 768)*len(data)
        assert len({counts[w] for w in "MBS"})==1
        changes=sum(int(r["changes"]) for r in data)
        assert (changes>0)==(j["camp"]=="Jolt")
        cfg=read(d/"config.json")
        assert float(data[-1]["optimizer"])==(120 if is_ppo else 1)*j["until"]
        output.append(dict(stage=phase,**{k:cfg[k] for k in ("method","camp","seed","rate","width")},
            rounds=len(data),steps=1536*len(data),optimizer_steps=(120 if is_ppo else 1)*len(data),
            **counts,changes=changes,wall=done["wall"],cpu=done["cpu"],init=cfg["init"],
            final=done["final"],poses=done["poses"],initial_worlds=done["initial_worlds"],
            metres=avg(last,"metres"),early_sat=sat(data[:32]),saturation=sat(last),sigma=avg(last,"std"),
            ratio_clip=avg(last,"ratio_clip") if is_ppo else None,
            actor=last[-1]["actor"],critic=last[-1]["critic"]))
    return output


def compare():
    rows=[]
    for j in jobs("compare"):
        d=j["path"]
        conf=read(d/"config.json")
        m,s=conf["method"],conf["seed"]
        for epoch in [0,64,128,256,384,512]:
            rows.append(dict(method=m,seed=s,round=epoch,**score(d,epoch)))
    ix=unique(rows,"method","seed","round")
    for r in rows:
        r["PPO_minus_method"]=ix["PPO",r["seed"],r["round"]]["score"]-r["score"]
        require_close(ix[r["method"],r["seed"],0]["score"],ix["PPO",r["seed"],0]["score"],0.)
    table("algorithm_seed",rows)
    scores=["fixed","changed","score","inverted_s","bounded","torso_head_s","PPO_minus_method"]
    table("algorithm_summary",reduce_rows(rows,["method","round"],scores))
    table("algorithm_spread",profile([r for r in rows if r["round"]==512],["method"],scores))
    for m in METHODS:
        final=[r for r in rows if r["method"]==m and r["round"]==512]
        print(m,np.round([r["score"] for r in final],2),round(avg(final,"score"),2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sections",nargs="*",default=["compare","study","train"])
    args=parser.parse_args()
    if "compare" in args.sections:
        compare()
    if "study" in args.sections:
        study()
    if "train" in args.sections:
        table("training",[r for phase in ("grid","advance","study","screen","compare") for r in train_report(phase)])
