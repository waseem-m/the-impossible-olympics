"""Paired athlete-seed analyses with course-resampling sensitivity."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import t as student

from academy.examine import CURVE,PASSKEYS,SHIFT,PROBE
from academy.environment import EXAMS
from academy.tables import ARMS,STATUS,SKILLS,SAFETY,TYPE,index
from academy.timetable import PREP,GRAD,plan,ends

FAMILY = ("ramp","academy","mix","revisit")
DRAWS = 16000
EARLY = {name:ends(sequence) for name,sequence in {
    "ramp":[("low",32)], "academy":PREP, "revisit":GRAD,
    "no-up":(*PREP[:3],("stride",24),PREP[-1]),
    "run-first":(PREP[2],*PREP[:2],*PREP[3:])}.items()}


def save(path,rows):
    with path.open("x") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v
                        for k,v in r.items()})


def mean(values):
    return float(np.mean(values))


def maybe(a):
    v = np.asarray(a)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None


def duet(candidate,ref):
    assert np.array_equal(candidate["key"],ref["key"])
    a,b = candidate["success"].astype(bool),ref["success"].astype(bool)
    both = a&b
    faster = candidate["stop"]<ref["stop"]
    slower = candidate["stop"]>ref["stop"]
    w = a&(~b|faster)
    l = b&(~a|slower)
    draw = both&(~faster)&(~slower)
    dq = (~a)&(~b)
    assert np.all(sum(x.astype(int) for x in (w,l,draw,dq))==1)
    return dict(win=int(w.sum()),loss=int(l.sum()),tie=int(draw.sum()),both_out=int(dq.sum()),
                both_valid=int(both.sum()),net=mean(w)-mean(l),
                time_delta_s=maybe((candidate["stop"][both]-ref["stop"][both])*.002))


def report(rows):
    t = SKILLS[rows["skill"][0]]
    n = len(rows)
    y = rows["success"].astype(bool)
    fall = rows["fall"]>=0
    status = rows["status"]
    counts = {s:int((status==i).sum()) for i,s in enumerate(STATUS)}
    assert counts["pass"]==y.sum() and sum(counts.values())==n
    trials = t in ("low","stride","race","tour","long")
    prefix = rows["prefix"]
    active = (rows["leads"]>=6)&(rows["late"]>=1)
    approach = rows["approach"]
    after = rows["exit"]
    through = np.isfinite(approach)&np.isfinite(after)
    # Mutually exclusive reasons for a failed stationary command.
    outside = (~fall)&(rows["zone"]==0)
    unsteady = (~fall)&(rows["zone"]==1)&(rows["rest"]==0)
    return dict(n=n,success=mean(y),prefix=mean(prefix),jumps=mean(rows["jumps"]),
                metres=mean(rows["metres"]),fell=mean(fall),hit=mean(rows["hit"]>=0),
                rest=mean(rows["rest"]),outside=mean(outside),unsteady=mean(unsteady),
                exposed=mean(rows["exposed"]),lead_changes=mean(rows["leads"]),
                late_changes=mean(rows["late"]),gait=mean(active&y),
                verified=mean(rows["sweep"]==1),
                reach=int(np.isfinite(approach).sum()),through=int(through.sum()),
                approach_mps=maybe(approach),exit_minus_approach=maybe(after[through]-approach[through]),
                legal_s=maybe(rows["stop"][y]*.002) if trials else None,
                by_8s=mean(y&(rows["stop"]<=4000)) if trials else None,
                **counts,**{"cleared_"+str(k):int((prefix==k).sum()) for k in range(4)})


@lru_cache(None)
def flips(n):
    assert 2<=n<=20
    return 1.-2.*((np.arange(2**n)[:,None]>>np.arange(n))&1)


def estimate(d,level=.95):
    d = np.asarray(d,dtype=float)
    assert d.ndim==1 and np.isfinite(d).all() and len(d)>1
    center = mean(d)
    half = float(student.ppf(.5+level/2,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return dict(estimate=center,lower=center-half,upper=center+half,
                positive=int((d>1e-12).sum()),negative=int((d< -1e-12).sum()))


def sign_p(d):
    # Exact sign randomization under a symmetric paired null, including ties.
    values = np.asarray(d,dtype=float)
    return mean(abs(flips(len(values))@values)>=abs(values.sum())-1e-12)


def holm(p):
    p = np.asarray(p,dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def crossed(delta,draws=DRAWS,seed=282716):
    """Paired resampling by seed and, within each of six fixed bar orders, by reset."""
    n,k = delta.shape
    assert k%6==0
    rng = np.random.default_rng(seed)
    ws = rng.multinomial(n,np.full(n,1/n),draws)/n
    wk = np.empty((draws,k))
    q = k//6
    for r in range(6):
        wk[:,r::6] = rng.multinomial(q,np.full(q,1/q),draws)/k
    return np.sum((ws@delta)*wk,axis=1)


def retention(early,late):
    mastered = early>=.75
    return dict(acquired=int(mastered),severe=int(mastered and late<=.25 and early-late>=.50),
                then=early,now=late,change=late-early)


class Review:
    def __init__(self,path):
        with np.load(path) as f:
            assert tuple(f["arms"])==ARMS and tuple(f["skills"])==SKILLS
            assert tuple(f["status"])==STATUS and tuple(f["safety"])==SAFETY
            self.seeds = list(map(int,f["seeds"]))
            self.slots = int(f["slots"])
            self.data = f["exam"]
        assert self.data.dtype==TYPE
        self.blocks = index(self.data)
        assert set(self.seeds)==set(self.data["seed"])
        for seed in self.seeds:
            for a in ARMS:
                for u in CURVE:
                    for t in EXAMS:
                        assert len(self.blocks[seed,a,u,t])==(96 if t=="race" and u in (64,128) else 24)
                for t in SHIFT:
                    assert len(self.blocks[seed,a,128,t])==48

    def tests(self,name,unit=128,skill="race",field="success",short=False):
        blocks = [self.blocks[s,name,unit,skill] for s in self.seeds]
        values = np.stack([a[field] for a in blocks]).astype(float)
        return values[:,:len(PROBE)] if short else values

    def scores(self,*args,**kwargs):
        return self.tests(*args,**kwargs).mean(axis=1)

    def earlier(self):
        rows = []
        for seed in self.seeds:
            for arm,timing in EARLY.items():
                for t,u in timing.items():
                    early = self.blocks[seed,arm,u,t]
                    final = self.blocks[seed,arm,128,t]
                    assert np.array_equal(early["key"],final["key"])
                    f = report(final)
                    rows.append(dict(arm=arm,seed=seed,skill=t,boundary=u,
                        **retention(mean(early["success"]),mean(final["success"])),
                        late_fall=f["fell"],late_outside=f["outside"],late_unsteady=f["unsteady"]))
        return rows

    def curves(self):
        histories,bursts = [],[]
        for seed in self.seeds:
            for a in ARMS:
                for task in EXAMS:
                    y = np.array([mean(self.blocks[seed,a,u,task][:len(PROBE)]["success"]) for u in CURVE])
                    p = np.array([mean(self.blocks[seed,a,u,task][:len(PROBE)]["prefix"]) for u in CURVE])
                    def when(level):
                        first = np.flatnonzero((y[1:]>=level)&(y[:-1]>=level))
                        return CURVE[first[0]+1] if len(first) else None
                    m = when(.75)
                    lost = int(m is not None and y[-1]<=.25)
                    histories.append(dict(arm=a,seed=seed,skill=task,area=np.trapezoid(y,dx=1/16),
                        prefix_area=np.trapezoid(p,dx=1/16),quarter=when(.25),mastery=m,severe=lost))
            order = plan("revisit",seed)
            for u in range(52,128,10):
                practiced = order[u:u+2]
                for t in sorted(set(practiced)|{"race"}):
                    left,right = [self.blocks[seed,"revisit",v,t][:len(PROBE)] for v in (u,u+2)]
                    assert np.array_equal(left["key"],right["key"])
                    pre,post = mean(left["success"]),mean(right["success"])
                    bursts.append(dict(seed=seed,pair=u,skill=t,units=practiced.count(t),
                        first=practiced[0],second=practiced[1],before=pre,after=post,change=post-pre,
                        prefix_change=mean(right["prefix"])-mean(left["prefix"])))
        return histories,bursts

    def primary(self):
        base = self.tests("direct")
        rows = []
        for a in FAMILY:
            change = self.tests(a)-base
            seed = change.mean(axis=1)
            lo,hi = np.quantile(crossed(change),[.00625,.99375])
            rows.append(dict(arm=a,reference="direct",**estimate(seed,.9875),cross_lower=lo,
                             cross_upper=hi,sign_p=sign_p(seed)))
        for r,p in zip(rows,holm([r["sign_p"] for r in rows])):
            r["holm"] = p
        return rows

    def contrasts(self,histories):
        rows = []
        def add(name,left,right,values):
            rows.append(dict(question=name,arm=left,reference=right,**estimate(values)))
        def breadth(a):
            return np.mean([self.scores(a,128,t) for t in EXAMS[:-1]],axis=0)
        for a in ARMS:
            if a=="direct":
                continue
            add("target_dose",a,"direct-64",self.scores(a)-self.scores("direct",64))
            both = [x for x in ("direct","academy") if x!=a]
            for ref in both:
                for field in ("success","prefix"):
                    add(field,a,ref,self.scores(a,field=field)-self.scores(ref,field=field))
                add("breadth",a,ref,breadth(a)-breadth(ref))
                for name in ("area","prefix_area"):
                    def curve_sum(arm):
                        return np.array([r[name] for r in histories if r["arm"]==arm and r["skill"]=="race"])
                    add(name,a,ref,curve_sum(a)-curve_sum(ref))
                for task in SHIFT:
                    add(task,a,ref,self.scores(a,128,task)-self.scores(ref,128,task))
        for t in EXAMS:
            add(t+"-after-vertical","academy-36","no-up-36",self.scores("academy",36,t)-self.scores("no-up",36,t))
            add(t+"-retention","revisit","academy",self.scores("revisit",128,t)-self.scores("academy",128,t))
        return rows

    def write(self,dest):
        dest.mkdir(parents=True,exist_ok=True)
        cells,head_to_head = [],[]
        for (seed,a,u,t),block in self.blocks.items():
            cells.append(dict(arm=a,seed=seed,unit=u,skill=t,**report(block)))
            if t=="race" and u==128:
                for b in ARMS:
                    if b!=a:
                        head_to_head.append(dict(arm=a,seed=seed,opponent=b,
                            **duet(block,self.blocks[seed,b,128,"race"])))
        histories,bursts = self.curves()
        rows = []
        for arm in ARMS:
            y = self.scores(arm)
            subset = [r for r in cells if r["arm"]==arm and r["skill"]=="race" and r["unit"]==128]
            n = len(y)*len(PASSKEYS)
            rows.append(dict(arm=arm,starts=n,legal=sum(r["pass"] for r in subset),
                **estimate(y),seeds_legal=int((y>0).sum()),seed_median=float(np.median(y)),
                min_seed=float(y.min()),max_seed=float(y.max()),
                **{k:mean([r[k] for r in subset]) for k in ("prefix","jumps","metres","hit","fell","verified","by_8s")},
                area=mean([r["area"] for r in histories if r["skill"]=="race" and r["arm"]==arm]),
                breadth=mean([self.scores(arm,128,t) for t in EXAMS[:-1]])))
        for name,table in (("cells",cells),("final",rows),("primary",self.primary()),
                           ("head_to_head",head_to_head),("curves",histories),("retention",self.earlier()),
                           ("refreshers",bursts),("secondary",self.contrasts(histories))):
            save(dest/(name+".csv"),table)
        print(len(self.seeds),"independent seed blocks,",len(self.data),"exam runs")
        for r in rows:
            print(r["arm"],r["legal"],r["starts"],round(r["prefix"],3),r["seeds_legal"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("dest",type=Path)
    a = p.parse_args()
    Review(a.input).write(a.dest)
