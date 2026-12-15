"""Post hoc evaluation of two frozen cohorts on each other's fixed starts."""
import argparse
from multiprocessing import get_context

from batch import location, read, write_json, records, instantiate
from crossed import cross
from evaluate import require_close
from protocol import CAMPS, DATA, ROOT, SEEDS, digest, starts
from replicate import locked, PAIRS, new_bank, direct
from results import EVENTS, SUMMARY_KEYS, one_seed, reduce_rows, profile, unique, table, TABLES

BASE = DATA / "banks"
SETS = ("study", "replication")
KEYS = {"study": list(SEEDS["study"]), "replication": list(PAIRS)}
PANELS = {"study": starts("study"), "replication": new_bank()}
MEASURES = [k for k in SUMMARY_KEYS if k not in ("Blitz", "medley")]


def jobs():
    for label in SETS:
        other = SETS[1-SETS.index(label)]
        for s in KEYS[label]:
            yield label, s, other


def run(job):
    cohort, seed, panel = job
    path = BASE / str(seed)
    if (path / "verified.json").is_file():
        for key, sha in read(path / "verified.json")["hashes"].items():
            assert digest(path / key) == sha
        return
    roots = {c[0]: location(cohort, seed, c) for c in CAMPS[1:]}
    actors = {tag: instantiate(folder,1024) for tag,folder in roots.items()}
    hashes = {tag: digest(folder/"1024.pt") for tag,folder in roots.items()}
    cross(seed,actors,hashes,PANELS[panel],path,pair_only=True)


def summarize():
    pairs = []
    for cohort, seed, panel in jobs():
        bank = PANELS[panel]
        data, _, _, natural, _ = one_seed(seed, bank, BASE / str(seed), pair_only=True)
        group = data + [dict(r,event="All") for r in data]
        row = reduce_rows(group, ["seed","event","cut"], MEASURES)
        assert len(row)==20
        t, = [r["T"] for r in row if r["event"]=="Sleepy" and r["cut"]=="finish"]
        require_close(direct(natural,len(bank)),t)
        pairs += [dict(cohort=cohort,panel=panel,**r) for r in row]
    assert len(pairs)==24*20
    for cohort, name in zip(SETS, ["seed_event","repeat_pairs"]):
        raw = records(TABLES/(name+".csv"))
        assert len(raw)==len(KEYS[cohort])*20
        for r in raw:
            assert int(r["seed"]) in KEYS[cohort]
            pairs.append(dict(cohort=cohort,panel=cohort,seed=int(r["seed"]),event=r["event"],
                              cut=r["cut"], **{k:float(r[k]) for k in MEASURES}))
    table("bank_pairs", pairs)
    cells = table("bank_cells",profile(pairs,["cohort","panel","event","cut"],MEASURES))
    ix = unique(cells,"cohort","panel","event","cut","metric")
    effects=[]
    old,new=SETS
    for event in ("Sleepy","Moon","Butter","All"):
        for k in ["T","P","C","S","W","G","TE","TX","I"]:
            def val(a,b):
                return ix[a,b,event,"finish",k]["mean"]
            a,b,c,d = val(old,old),val(old,new),val(new,old),val(new,new)
            policies = ((c-a)+(d-b))/2
            starts_term = ((b-a)+(d-c))/2
            require_close(policies+starts_term,d-a)
            effects.append(dict(event=event,metric=k,old_old=a,old_new=b,new_old=c,new_new=d,
                total=d-a,cohort=policies,starts=starts_term,interaction=(d-c)-(b-a)))
            if k=="T":
                print(event, "T begins and ends",round(a,3),round(d,3),
                      "policies and starts",round(policies,3),round(starts_term,3))
    table("bank_check",effects)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=4)
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    locked()
    assert (DATA/"replication/result.json").is_file()
    BASE.mkdir(exist_ok=True)
    write_json(BASE/"protocol.json",dict(plan=digest(ROOT/"design/BANK_CHECK.md"),
               study=digest(TABLES/"seed_event.csv"),replication=digest(TABLES/"repeat_pairs.csv"),
               seeds=KEYS,starts=PANELS))
    if not args.summarize:
        with get_context("fork").Pool(args.j) as pool:
            pool.map(run,list(jobs()),chunksize=1)
    summarize()
