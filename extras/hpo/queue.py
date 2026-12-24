"""Policy for selecting complete blocks. Discovery uses development outcomes only."""
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from hpo.design import (BASE, HORIZONS, METHODS, REPEAT, SEEDS, block, initial_sobol_end,
                        lanes, mechanism_blocks, milestones, sobol, sobol_block)
from hpo.score import comparison
from tier1.common import read, save


def track(family):
    return "physics" if family in ("switch","running") else "hurdles"


@lru_cache(maxsize=256)
def saved_rows(leaf):
    return read(leaf)["rows"]


def rated(path, end, split="dev"):
    leaf=path/f"{split}-{end}.json"
    return saved_rows(leaf) if leaf.is_file() else None


def evidence(root, b, end=None, split="dev"):
    end=b["end"] if end is None else end
    if (root/"invalid"/f"{b['id']}-{end}-{split}.json").is_file():
        return None
    values={}
    for method,label,_,seed,ident in lanes(b):
        result=rated(root/"runs"/ident,end,split)
        if result is None:
            return None
        values[method,label,seed]=result
    if b["family"]=="running" and set(b["methods"])=={"T5","T6"}:
        semantics={}
        for method,label,_,seed,ident in lanes(b):
            exposure=read(root/"runs"/ident/f"policy-{end}.json")["exposure"]
            if sum(exposure)!=end or semantics.setdefault((label,seed),exposure)!=exposure:
                quarantine(root,b,end,split,f"Unmatched law exposure for seed {seed}")
                return None
    return values


def quarantine(root,b,end,split,reason):
    p=root/"invalid"/f"{b['id']}-{end}-{split}.json"
    if not p.exists():
        save(p,dict(reason=reason,block=b["id"],end=end,split=split))


def contrasts(root,b,end=None,split="dev"):
    rows=evidence(root,b,end,split)
    if rows is None:
        return None
    try:
        return [dict(method=method,recipe=label,seed=seed,run=ident,
                     **comparison(b["family"],rows[method,label,seed],rows[method,"base",seed]))
                for method,label,_,seed,ident in lanes(b) if label!="base"]
    except AssertionError:
        quarantine(root,b,b["end"] if end is None else end,split,"Unmatched keys, starting states or physics")
        return None


def grouped(rows):
    result={}
    for r in rows:
        result.setdefault((r["method"],r["recipe"]),[]).append(r)
    return result


def utility(row):
    # Fraction of the registered practical margin.
    return max(row["gain"]/(.05 if row["family"] in ("running","switch") else .04),row["speed"]/.03)


def recipe_winners(b, results):
    by_method={}
    for (method,label),group in grouped(results).items():
        needed=min(2,len(b["seeds"]))
        gain=fmean(x["gain"] for x in group)
        pace=fmean(x["speed"] for x in group)
        threshold=.05 if track(b["family"])=="physics" else .04
        if all(x["safe"] for x in group) and ((gain>=threshold and sum(x["gain"]>0 for x in group)>=needed)
                or (pace>=.03 and sum(x["speed"]>=.03 for x in group)>=needed)):
            rank=(max(gain/threshold,pace/.03),label)
            if method not in by_method or rank>by_method[method]:
                by_method[method]=rank
    return sorted({value[1] for value in by_method.values()})


def extension(root,b,rows):
    f=b["family"]
    next_end=next((n for n in HORIZONS[f] if n>b["end"]),None)
    if next_end is None:
        return None
    prior=max((n for n in HORIZONS[f] if n<b["end"]),default=0)
    before=contrasts(root,b,prior) if prior else None
    before={(r["method"],r["recipe"],r["seed"]):r for r in before or []}
    retain={}
    margin=.025 if track(f)=="physics" else .02
    for (method,label),pair in grouped(rows).items():
        gains=[r["gain"] for r in pair]
        previous=[before.get((method,label,r["seed"])) for r in pair]
        previous=[r["gain"] for r in previous if r is not None]
        changed=(previous and (fmean(previous)*fmean(gains)<0 or fmean(gains)-fmean(previous)>=margin))
        if min(gains)<0<max(gains) or changed:
            retain[label]=max(retain.get(label,float("-inf")),fmean(gains))
    if b.get("focus")=="sobol":
        agg={}
        for r in rows:
            agg.setdefault(r["recipe"],[]).append(r["gain"])
        if agg:
            best=max(agg,key=lambda k:(fmean(agg[k]),k))
            sentinel=sorted(k for k in agg if k!=best)
            # Register the random order using a block-specific deterministic offset.
            from hpo.design import digest
            keep={best}
            if sentinel:
                keep.add(sentinel[int(digest(b["id"])[:8],16)%len(sentinel)])
        else:
            return None
    elif retain:
        keep={max(retain,key=lambda k:(retain[k],k))}
    else:
        return None
    return block(f"{b['id']}-extend-{next_end}",f,
                 {k:v for k,v in b["recipes"].items() if k=="base" or k in keep},
                 next_end,seeds=b["seeds"],extension=b["extension"]+1,basis=b["id"])


def register_followups(root, blocks, admitted):
    existing={b["id"] for b in blocks}
    families_confirmed={b["family"] for b in blocks if b.get("focus")=="confirm"}
    nonpreemptible={track(b["family"]) for b in blocks
                   if b.get("extension") and b.get("focus")!="confirm" and b["id"] in admitted}
    for b in list(blocks):
        if b["id"] not in admitted or b.get("focus") in ("confirm","replication"):
            continue
        rows=contrasts(root,b)
        if rows is None:
            continue
        labels=recipe_winners(b,rows)
        if labels and len(b["seeds"])==2:
            c=block(b["id"]+"-third",b["family"],{k:v for k,v in b["recipes"].items() if k=="base" or k in labels},
                    b["end"],seeds=SEEDS,basis=b["id"],focus="third")
        elif labels and b["family"] not in families_confirmed:
            c=block(b["id"]+"-confirm",b["family"],{k:v for k,v in b["recipes"].items() if k=="base" or k in labels},
                    b["end"],seeds=REPEAT,basis=b["id"],focus="confirm")
            families_confirmed.add(b["family"])
        elif track(b["family"]) not in nonpreemptible or b["extension"] or b.get("focus")=="sobol":
            c=extension(root,b,rows)
        else:
            c=None
        if c and c["id"] not in existing:
            blocks.append(c)
            existing.add(c["id"])


def diagnostic(root, b):
    threshold={"ratio":.22,"saturation":.25,"critic":2.,"grad":.5}
    focus=b["focus"]
    samples=[]
    import json
    for other in (root/"runs").glob(f'{b["family"]}-*/updates.jsonl'):
        with other.open() as stream:
            from collections import deque
            rows=deque(stream,maxlen=12)
        for line in rows:
            row=json.loads(line)
            samples.append(dict(ratio=row["clipped_ratio"],saturation=row["action_clip"],
                critic=row["grad"][1]/max(.00001,row["grad"][0]),grad=sum(x*x for x in row["grad"])**.5)[focus])
    return len(samples)>=12 and fmean(samples)>=threshold[focus]


def next_sobol(blocks, registered):
    counts={f:sum(1 for b in blocks if b.get("focus")=="sobol" and b["family"]==f) for f in BASE}
    # Each call offers all tracks; the dispatcher can pick the next feasible case.
    for f in sorted(BASE,key=lambda f:(counts[f],list(BASE).index(f))):
        offset=counts[f]*4
        proposals=registered[f][offset:offset+4] if offset<48 else list(sobol(f,4,skip=offset))
        yield sobol_block(f,offset,proposals)


def rank(b, active, done, last_followup=None):
    focus=b.get("focus")
    if b["id"] in active:
        return (0,b["id"])
    if b["id"] in ("switch-warm","wide-warm"):
        return (1,b["id"])
    if b["id"] in ("running-cross","hurdle-cross"):
        return (2,b["id"])
    if focus=="confirm":
        return (4 if last_followup=="confirm" else 3,b["id"])
    if b["extension"]:
        return (4 if last_followup=="extension" else 3,b["id"])
    if focus=="third":
        return (4,b["id"])
    return (6 if focus=="sobol" else 5,b["id"])
