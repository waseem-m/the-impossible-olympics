"""Archive screening from training metadata and policy shapes only."""
from collections import Counter
import re
from .files import (LEDGER, SOURCE, OUT, data, dump, read, sha, table, weight, mean_shape)


def screening(check=False):
    entries={row["trial"]:row for row in data(LEDGER) if row["task"]=="walk"}
    cfg={n:read(SOURCE/n/"config.json") for n in entries}
    def root(n,path=()):
        if n in path:
            raise ValueError(path)
        x=cfg[n]["cfg"]
        key=x.get("init")
        if not key:
            return f'{n}-{x["seed"]}'
        if key=="Walker":
            return key
        src=key.removeprefix("results/")
        group,mark=src.rsplit("/",1)
        assert group in entries and mark.endswith(".pt")
        if check:
            assert sha(SOURCE/src)==cfg[n]["parent"]
        return root(group,path+(n,))

    for name,raw in cfg.items():
        conf=raw["cfg"]
        origin=root(name)
        path=SOURCE/name
        n=conf["rounds"]
        stamps=sorted(int(f.stem) for f in path.glob("*.pt") if f.stem.isdigit())
        inputs,width=map(int,re.search(r"in_features=(\d+), out_features=(\d+)",raw["net"]).groups())
        assert stamps[-1]==n
        flags=[]
        if inputs!=413 or width!=64:
            flags.append("interface")
        if any(not conf.get(k) for k in ("range_preview","landing","phase")):
            flags.append("sensors")
        if conf.get("hold",1)!=1 or conf.get("link")==0:
            flags.append("control")
        if len(stamps)<2:
            flags.append("epochs")
        if check:
            for mark in (stamps[0],stamps[-1]):
                f=path/f"{mark}.pt"
                w=weight(f)
                assert tuple(w["mlp_extractor.policy_net.0.weight"].shape)==(width,inputs)
                if tuple(w["log_std"].shape)!=(6,):
                    flags.append("spread")
                if not flags:
                    assert mean_shape(w)==(413,64,31046)
                assert sha(f)==(entries[name]["final_sha256"] if mark else raw["initial"])
        yield dict(trial=name,seed=conf["seed"],init=conf.get("init",""),root=origin,
                   observations=inputs,width=width,checks=len(stamps),first=stamps[0],last=n,
                   decisions=entries[name]["ancestry_decisions"],eligible=int(not flags),
                   excluded="|".join(sorted(set(flags))),config=sha(path/"config.json"))


def publish():
    rows=list(screening(True))
    counts=Counter(r["root"] for r in rows if r["eligible"])
    assert len(rows)==170
    out=OUT/"historical"
    table(out/"walkers.csv",rows)
    dump(out/"roots.json",dict(eligible=counts,all_roots=Counter(r["root"] for r in rows),
                               index=sha(out/"walkers.csv"),ledger=sha(LEDGER)))
    print(len(rows),"biped fits",counts)


if __name__=="__main__":
    publish()
