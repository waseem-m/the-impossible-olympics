"""Descriptive paired analyses. Start-level SE never stands in for training variation."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean,stdev
from math import sqrt,isclose
from practice import ROOT,OUT,save,sha
from measure import export
from compare import KEYS,DEST,verify
from running import EVENTS


def rows(path):
    with path.open() as h:
        return list(csv.DictReader(h))


def split(rr,*cols):
    groups=defaultdict(list)
    for r in rr:
        groups[tuple(r[c] for c in cols)].append(r)
    return groups


def avg(rr,col):
    return mean(float(x[col]) for x in rr) if rr else None


def error(numbers):
    return stdev(numbers)/sqrt(len(numbers)) if len(numbers)>1 else None


def keyed(group):
    d={int(r["key"]):r for r in group}
    assert len(d)==len(group)
    return d


def difference(a,b,column,**extra):
    a,b=keyed(a),keyed(b)
    assert sorted(a)==sorted(b)==KEYS
    delta=[float(a[k][column])-float(b[k][column]) for k in KEYS]
    return dict(**extra,metric=column,n=len(delta),a=avg(a.values(),column),b=avg(b.values(),column),
                difference=mean(delta),se=error(delta),wins=sum(d>0 for d in delta),
                ties=sum(d==0 for d in delta),losses=sum(d<0 for d in delta))


def pairs(path):
    for task in ("cat","walk"):
        d=split(rows(path/task/"starts.csv"),"level","label")
        races=["Blitz","Jolt","Atlas"] if task=="cat" else ["Walker"]
        for level,label in d:
            if label not in ("race","teach"):
                continue
            for control in [*races,label+"Fixed",label+"Tall",label+"LowCue"]:
                if (level,control) not in d:
                    continue
                for metric in ("jumps","metres","clean","hits","finish","all_jumps"):
                    yield difference(d[level,label],d[level,control],metric,task=task,event=level,
                                     runner=label,control=control)
    d=split(rows(path/"physics"/"starts.csv"),"event","label")
    for w in EVENTS[1:]:
        for ev,other in d:
            if ev==w and other!="special":
                for metric in ("finish","seconds","metres","goal","changes","post2"):
                    yield difference(d[w,"special"],d[w,other],metric,task="physics",event=w,
                                     runner="special",control=other)
    d=split(rows(path/"pool"/"starts.csv"),"label")
    for other in ("old point","old body","longer"):
        for metric in ("metres","rms_drift"):
            yield difference(d["lane2",],d[other,],metric,task="pool",event="pool",runner="lane2",control=other)


def repeated(path):
    """One mean per training continuation. Count each key exactly once."""
    table=[]
    controls=[("pool","velocity","root",5,["metres","root","rms_drift"],[""]),
              ("pool","lane","driftFree",5,["metres","rms_drift"],[""]),
              ("cat","read","range",3,["jumps","hits","metres"],["high","varied","low"]),
              ("cat","read","blank",3,["jumps","hits","metres"],["high","varied","low"]),
              ("cat","laterread","laterrange",3,["jumps"],["high","varied"]),
              ("cat","laterread","laterordinary",3,["jumps"],["high","varied"])]
    for task,treatment,control,n,metrics,levels in controls:
        d=split(rows(path/task/"starts.csv"),"level","label")
        for level in levels:
            for measure in metrics:
                for i in range(n):
                    a=d[level,treatment+str(i)]
                    b=d[level,control+str(i)]
                    x=difference(a,b,measure,task=task,level=level,treatment=treatment,control=control,
                                 source=a[0]["source"],baseline=b[0]["source"],index=i)
                    table.append(x)
    return table


def by_distance(path):
    results=[]
    for task in ("cat","walk"):
        bars=rows(path/task/"bars.csv")
        rr=[r for r in bars if r["bar"]=="1" and r["label"] in ("race","teach")]
        for (label,level,x),block in sorted(split(rr,"label","level","x").items()):
            results.append(dict(task=task,label=label,level=level,x=x,n=len(block),height=avg(block,"height"),
                      clean=avg(block,"clean"),jumps=avg(block,"jump"),hits=mean(int(r["hit"])>=0 for r in block)))
    return results


def hurdle_series(starts,bars):
    """All jumps and longest perfect prefix, keeping non-encounters in the cohort."""
    def identity(r):
        return (r["task"],r["level"],r["label"],r["source"])
    gates=defaultdict(dict)
    for b in bars:
        key=identity(b)+(int(b["key"]),)
        j=int(b["bar"])
        assert 1<=j<=7 and j not in gates[key]
        gates[key][j]=b
    buckets=defaultdict(list)
    for r in starts:
        buckets[identity(r)].append(r)
    for (task,level,label,source),rr in buckets.items():
        n=len(rr)
        tally={j:Counter() for j in range(1,8)}
        for r in rr:
            run=gates.pop(identity(r)+(int(r["key"]),))
            assert len(run)==7
            perfect=True
            counts=Counter()
            for j,T in tally.items():
                b=run[j]
                hit=int(b["hit"])>=0
                crossed=int(b["cross"])>=0
                passed=int(b["passed"])>=0
                jump=int(b["jump"])==1
                clean=int(b["clean"])==1
                assert clean==(passed and not hit)
                assert not jump or (clean and crossed and int(b["stable"]) and float(b["flight"])>=.08)
                stats=dict(hits=hit,encounter=hit or crossed,jumps=jump,clean=clean)
                counts.update(stats)
                T.update(stats)
                if perfect and not jump:
                    cause="hit_first" if hit else "other_pass" if passed else "incomplete" if crossed else "absent"
                    T[cause]+=1
                    perfect=False
                T["streak"]+=perfect
                T["streak_and_finish"]+=perfect*int(r["finish"])
            for field in ("jumps","clean","hits"):
                assert counts[field]==int(r[field])
            assert int(r["all_jumps"])==int(perfect and int(r["finish"]))
        prior=n
        for j,T in tally.items():
            fields=("jumps","encounter","hits","clean","streak","streak_and_finish","hit_first","other_pass","incomplete","absent")
            assert T["streak"]<=prior
            assert sum(T[f] for f in fields[-4:])==prior-T["streak"]
            yield dict(task=task,level=level,label=label,source=source,bar=j,n=n,
                jump_per_encounter=T["jumps"]/T["encounter"] if T["encounter"] else None,
                **{tag:T[tag] for tag in fields})
            prior=T["streak"]
    assert not gates


def stages(path):
    """Live records freeze position after a fall. Validate every recovery difference."""
    for r in rows(path/"physics"/"starts.csv"):
        x={i:float(r["x"+str(i)]) for i in (5,10,12,14,15,20)}
        if r["event"]=="mix":
            x[17]=float(r["x17"])
            assert isclose(float(r["post2"]),x[17]-x[15],abs_tol=1e-12)
        else:
            assert isclose(float(r["post2"]),x[14]-x[12],abs_tol=1e-12)
        assert x[20]==float(r["metres"])
        t=float(r["seconds"])
        assert all(y==x[20] for k,y in x.items() if k>=t)
        if r["event"]=="mix":
            phases={"approach":x[5],"moon":x[10]-x[5],"ice":x[15]-x[10],"end":x[20]-x[15]}
        else:
            phases={"approach":x[5],"window":x[12]-x[5],"recovery":x[14]-x[12],"end":x[20]-x[14]}
        assert isclose(sum(phases.values()),x[20],abs_tol=1.e-10)
        if r["event"]=="mix":
            phases["after_mix_2s"]=x[17]-x[15]
        yield dict(label=r["label"],event=r["event"],key=r["key"],metres=r["metres"],seconds=t,
                   finish=r["finish"],goal=r["goal"],**phases)


def cue_stats(folder):
    """Preserve zeros for unseen or unreached outcomes in unconditional means."""
    records=rows(folder/"branches.csv")
    contrasts=rows(folder/"paired.csv")
    d=split(records,"task","label","key")
    for group in d.values():
        assert len({r["pre"] for r in group})==len({r["decision"] for r in group})==1
        assert all(r["complete"]=="1" for r in group)
        for r in group:
            if r["collision"]=="0":
                assert r["jump"]=="" and int(r["impact"])<0
            elif r["jump"]=="1":
                assert r["hit"]=="0" and r["clean"]=="1" and r["stable"]=="1"
    for (task,label,number),group in split(contrasts,"task","label","number").items():
        for denom in ("all","observed","bothCross"):
            if denom=="observed":
                block=[r for r in group if r["observed"]=="1"]
            elif denom=="bothCross":
                block=[r for r in group if r["mark12_crossed"]=="1" and r["mark40_crossed"]=="1"]
            else:
                block=group
            out=dict(task=task,label=label,source=group[0]["source"],gate=int(number),subset=denom,
                     n=len(block),offered=len(group))
            if not block:
                yield out
                continue
            for c in ("observed","control_response","mark12_reached","mark40_reached","mark12_crossed","mark40_crossed"):
                out[c]=sum(int(r[c]) for r in block)
            for name,col in (("gap_cm","marker_gap_difference"),("early_cm","early_gap_difference"),
                             ("cross_cm","marker_floor_cross_difference"),("torso_cm","marker_torso_difference"),
                             ("benefit","high_jump_difference"),("low_benefit","low_jump_difference"),
                             ("benefit_fixed","high_fixed_difference"),("low_benefit_fixed","low_fixed_difference")):
                if col not in block[0]:
                    continue
                values=[float(r[col])*(100 if name.endswith("_cm") else 1.) for r in block]
                out[name]=mean(values)
                out[name+"_se"]=error(values)
                out[name+"_positive"]=sum(v>1e-6 for v in values)
                out[name+"_negative"]=sum(v< -1e-6 for v in values)
            grouped=split([z for r in block for z in d[task,label,r["key"]]],"branch")
            for (branch,),rr in grouped.items():
                assert len(rr)==len(block)
                for label2,col in (("gap_cm","peak_gap"),("flight","flight"),("jump","jump"),("hit","hit")):
                    if rr[0][col]!="":
                        out[branch+"_"+label2]=avg(rr,col)*(100. if col=="peak_gap" else 1.)
            assert isclose(out["high_jump"]-out["under_jump"],out["benefit"],abs_tol=1.e-10)
            assert isclose(out["mark40_gap_cm"]-out["mark12_gap_cm"],out["gap_cm"],abs_tol=1.e-9)
            yield out


def response(path):
    """Dose diagnostics reuse the same post-freeze paired recordings."""
    groups=split(rows(path/"cue1"/"branches.csv"),"task","label","key")
    for (task,label,key),group in groups.items():
        assert len(group)==10
        b={r["branch"]:r for r in group}
        a,m,z=(b["mark"+str(i)] for i in (12,26,40))
        lo,hi=b["low"],b["high"]
        cm=[float(x["peak_gap"])*100 for x in (a,m,z)]
        increments=[cm[1]-cm[0],cm[2]-cm[1]]
        all_pass=int(all(x["jump"]=="1" for x in (lo,b["mid"],hi)))
        ends=int(lo["jump"]==hi["jump"]=="1")
        row=dict(task=task,label=label,source=lo["source"],key=int(key),
                 x=lo["bar"],seen=int(lo["observed"]),
                 all_cross=int(all(r["crossed"]=="1" for r in (a,m,z))),
                 marker12=cm[0],marker26=cm[1],marker40=cm[2],
                 one_cm_up=int(min(increments)>=1.),one_cm_down=int(max(increments)<=-1.),
                 both_jumps=ends,all_jumps=all_pass,actual12=int(lo["jump"]),
                 actual26=int(b["mid"]["jump"]),actual40=int(hi["jump"]),
                 under40=int(b["under"]["jump"]))
        if ends:
            row.update(flight_s=float(hi["flight"])-float(lo["flight"]),
                       height_cm=100*(float(hi["peak_gap"])-float(lo["peak_gap"])),
                       takeoff_cm=100*(float(hi["off_m"])-float(lo["off_m"])))
        yield row


def response_summary(records):
    for (task,label),block in split(records,"task","label").items():
        assert sorted(int(r["key"]) for r in block)==KEYS
        both=[r for r in block if r["both_jumps"]]
        row=dict(task=task,label=label,source=block[0]["source"],n=len(block))
        for col in ("seen","all_cross","one_cm_up","one_cm_down","both_jumps","all_jumps",
                    "actual12","actual26","actual40","under40"):
            row[col]=sum(r[col] for r in block)
        row["demonstration"]=sum(int(bool(r["all_cross"] and r["one_cm_up"] and r["all_jumps"])) for r in block)
        assert row["demonstration"]<=min(row[x] for x in ("all_cross","one_cm_up","all_jumps"))
        for col in ("flight_s","height_cm","takeoff_cm"):
            row[col]=avg(both,col)
        for col in ("marker12","marker26","marker40"):
            row[col]=avg(block,col)
        yield row



def alignment(branches):
    """What fraction of a higher peak remains available at torso crossing?"""
    for (task,label,key),group in split(branches,"task","label","key").items():
        pair={r["branch"]:r for r in group}
        a,b=pair["mark12"],pair["mark40"]
        assert a["pre"]==b["pre"] and a["source"]==b["source"]
        assert a["collision"]==b["collision"]=="0"
        assert a["reading_cm"]=="12" and b["reading_cm"]=="40"
        tick_ms={"cat":10,"walk":2}[task]
        d=dict(task=task,label=label,source=a["source"],key=key)
        for r,h in ((a,"12"),(b,"40")):
            p,c=100*float(r["peak_gap"]),100*float(r["crossing_gap"])
            cross=int(r["cross"])
            top=int(r["peak_at"])
            assert (cross>=0)==bool(int(r["crossed"]))
            if cross<0:
                assert c==0.
            assert 0.<=c<=p+1.e-9
            valid=cross>=0 and p>0. and top>=0
            d["peak"+h]=p
            d["cross"+h]=c
            d["shortfall"+h]=p-c
            d["ms"+h]=abs(cross-top)*tick_ms if valid else None
        d["both"]=int(int(a["cross"])>=0 and int(b["cross"])>=0)
        d["change"]=d["cross40"]-d["cross12"]
        d["peak_change"]=d["peak40"]-d["peak12"]
        d["alignment"]=d["shortfall12"]-d["shortfall40"]
        assert abs(d["change"]-d["peak_change"]-d["alignment"])<1.e-9
        d["nearer_ms"]=None if None in (d["ms12"],d["ms40"]) else d["ms12"]-d["ms40"]
        yield d


def alignment_summary(data):
    for (task,label),rr in split(data,"task","label").items():
        for group in ("all","bothCross"):
            block=[r for r in rr if group=="all" or r["both"]]
            d=dict(task=task,label=label,source=rr[0]["source"],subset=group,n=len(block),offered=len(rr))
            for k in ("peak12","peak40","cross12","cross40","change","peak_change","alignment",
                      "ms12","ms40","nearer_ms"):
                values=[r[k] for r in block if k not in ("ms12","ms40","nearer_ms") or r["nearer_ms"] is not None]
                d[k]=mean(values) if values else None
                d[k+"_se"]=error(values)
            d["timed"]=len(values)
            d["lower_better"]=sum(int(r["peak_change"]<-.000001 and r["change"]>.000001) for r in block)
            if block:
                assert isclose(d["change"],d["peak_change"]+d["alignment"],abs_tol=1.e-9)
            yield d


def exposure(data,done,steps):
    """Assignments, approached barriers and actual decisions measure different things."""
    from running import HEIGHT_BANDS
    assert data["steps"]==steps
    assert [list(b) for b in HEIGHT_BANDS]==data["bands"]
    opened,seen,decisions=[data[k] for k in ("opened","seen","decisions")]
    assert len(opened)==len(seen)==len(decisions)==7
    assert len(set(opened))==1 and 0<opened[0] and done<=opened[0]
    assert sum(decisions)<=steps
    for i,(lo,hi) in enumerate(HEIGHT_BANDS):
        assert 0<=seen[i]<=opened[i] and decisions[i]>=seen[i]
        assert bool(decisions[i])==bool(seen[i])
        yield dict(low=lo,high=hi,assigned=opened[i],observed=seen[i],
                   seen_fraction=seen[i]/opened[i],actions=decisions[i],total=steps,
                   action_share=decisions[i]/steps)


def order_table(cues):
    from endpoints import order_sources
    for task in ("cat","walk"):
        for label,source in order_sources(task):
            folder=OUT/source.rsplit("/",1)[0]
            meta=json.loads((folder/"config.json").read_text())
            cfg=meta["cfg"]
            done=rows(folder/"progress.csv")[-1]
            assert int(done["steps"])==meta["steps"]
            assert len([r for r in cues if r["source"]==source and r["label"]==label and r["subset"]=="all"])==1
            entry=json.loads((folder/"bands.json").read_text())
            prev=None
            for item in exposure(entry,int(done["episodes"]),int(done["steps"])):
                if cfg["bar_order"]=="rise":
                    assert prev is None or prev>=item["observed"]
                    prev=item["observed"]
                yield dict(task=task,seed=cfg["seed"],order=cfg["bar_order"],label=label,
                           source=source,complete=int(done["episodes"]),**item)


def summary(path,out):
    assert not out.exists()
    rows_out={}
    rows_out["alignment"]=list(alignment(rows(path/"cue1"/"branches.csv")))
    rows_out["alignment_summary"]=list(alignment_summary(rows_out["alignment"]))
    rows_out["response"]=list(response(path))
    rows_out["response_summary"]=list(response_summary(rows_out["response"]))
    rows_out["paired"]=list(pairs(path))
    rows_out["training_pairs"]=repeated(path)
    from endpoints import estimates
    bank={name:rows(path/name/"starts.csv") for name in ("cat","walk","pool","physics")}
    rows_out["endpoints"]=list(estimates(bank,difference))
    rows_out["first_bar"]=by_distance(path)
    rows_out["sequence"]=[r for k in ("cat","walk") for r in hurdle_series(bank[k],rows(path/k/"bars.csv"))]
    rows_out["splits"]=list(stages(path))
    rows_out["cues"]=[r for k in (1,3,5) for r in cue_stats(path/f"cue{k}")]
    rows_out["assigned_and_seen"]=list(order_table(rows_out["cues"]))
    seeds=[]
    for key,rr in split(rows_out["training_pairs"],"task","level","treatment","control","metric").items():
        ds=[r["difference"] for r in rr]
        seeds.append(dict(task=key[0],level=key[1],treatment=key[2],control=key[3],metric=key[4],n_seeds=len(ds),
                      a=avg(rr,"a"),b=avg(rr,"b"),difference=mean(ds),training_sd=stdev(ds),minimum=min(ds),maximum=max(ds)))
    rows_out["seed_means"]=seeds
    all_summary=[]
    for task in ("cat","walk","pool","physics"):
        for r in rows(path/task/"summary.csv"):
            assert int(r["n"])==len(KEYS)
            if r["event"] not in ("ice","moon","leg","mix"):
                r.pop("post2",None)
            all_summary.append(r)
    rows_out["events"]=all_summary
    out.mkdir(parents=True)
    for name,data in rows_out.items():
        export(out/(name+".csv"),data)
        print(name,len(data))
    save(out/"saved.json",{p.name:sha(p) for p in sorted(out.glob("*.csv"))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEST)
    p.add_argument("--dest",type=Path,default=OUT/"analysis")
    a=p.parse_args()
    verify()
    summary(a.data,a.dest)
