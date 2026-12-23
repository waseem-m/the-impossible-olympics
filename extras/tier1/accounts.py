"""Account for logical budgets, auxiliary work and training history once per operation."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import argparse
import json
from tier1.common import FORK, root, read, sha, save, write_csv
from tier1.readout import COHORTS, HOME, unpack

BASES = {"cat": ("Vault", 12386304), "biped": ("Spring", 13893632)}


class Accounts:
    def __init__(self):
        self.ledger = []
        self.traces = []
        self.selection = []
        self.evaluations = defaultdict(lambda: dict(cases=0, commands=0, replayed=0,
                                                   audit_commands=0, simulation_s=0.))

    def record(self, line, seed, method, ref, inherited, own, count, weights, seconds,
               *, start="", cost=0, replay=0, optimizer_s=None, kind="motor", guide=""):
        self.ledger.append(dict(line=line, block=seed, role=method, kind=kind, parent=ref, guide=guide,
                                inherited=inherited, new=own, lifetime=inherited+own, optimizer=count,
                                charged_decisions=cost, replay_commands=replay, fit_s=seconds,
                                optimizer_s=optimizer_s, initial=start, actor=weights))

    def trials(self, line, n=0, commands=0, seconds=0., replay=0, audit=0):
        cell = self.evaluations[line]
        cell["cases"] += n
        cell["commands"] += commands
        cell["replayed"] += replay
        cell["audit_commands"] += audit
        cell["simulation_s"] += seconds

    def rival(self, line, seed, arm, folder, target):
        m = read(folder/"done.json")
        assert sha(folder/"updates.json") == m["updates"]
        assert sha(folder/"policy.pt") == m["weights"]
        assert m["steps"] == (32768 if arm == "layout" else 163840)
        assert m["mode"] == arm
        self.record(line, seed, arm, "", 0, m["steps"], m["optimizer_steps"], m["weights"],
                    m["seconds"], start=m["init"], cost=m["steps"], kind="opponent", guide=target)
        self.profile(line, seed, arm, read(folder/"updates.json"), m["steps"], "rewards")

    def profile(self, line, seed, arm, updates, samples, metric):
        """Training diagnostics on four disjoint quarters. Never used to choose a winner."""
        quarter = len(updates)//4
        assert len(updates) == 4*quarter
        assert [r["epoch"] for r in updates] == list(range(1, len(updates)+1))
        for j in range(1, 5):
            chunk = updates[(j-1)*quarter:j*quarter]
            self.traces.append(dict(line=line, block=seed, role=arm, quarter=j,
                                    decisions=j*samples//4, reward_logger=metric,
                                    reward_mean=fmean(z[metric] for z in chunk),
                                    approx_kl=fmean(z["approx_kl"] for z in chunk),
                                    clip_fraction=(fmean(z["clip_fraction"] for z in chunk)
                                                   if "clip_fraction" in chunk[0] else None)))

    def screens(self):
        for name in ("cat-calibration", "biped-calibration", "sd1-screen"):
            m = read(HOME/(name+".json"))
            self.trials(name, m["races"], m["commands"], m["seconds"])
        m = read(HOME/"rewind.json")
        self.trials("sd4-branches", m["trials"], m["commands"], m["seconds"],
                    audit=m["uninterrupted"])
        self.trials("sd4-uninterrupted", 50)

    def hurdle(self, d, line):
        b = d["body"]
        living = d["study"] == "living"
        base = root()/"living"/b if living else root()/"sd1"
        refs = {r["arm"]: r["actor"] for r in d["records"] if r["seed"] == 0}
        if living:
            who, old = BASES[b]
            fixed = {who: ("parent", old)}
        else:
            who, old = "Late", 13959168
            fixed = {"Early": ("early", 11599872), "Late": ("late", old)}
        for key, (arm, n) in fixed.items():
            self.record(line, 0, arm, key, n, 0, 0, refs[arm], 0., kind="reference")
        for s in d["blocks"]:
            for arm in d["methods"]:
                info = d["runs"][f"{s}-{arm}"]
                assert info["parent"] == refs["parent" if living else "late"]
                f = base/"motor"/f"{s}-{arm}"
                assert sha(f/"progress.json") == info["progress"]
                assert sha(f/"episodes.csv") == info["log"]
                self.record(line, s, arm, who, old, info["decisions"], info["steps"],
                            info["actor"], info["seconds"], start=info["start"], cost=info["decisions"],
                            replay=info["prefix_replays"], optimizer_s=info["optimizer_s"],
                            guide=("Early" if arm in ("kl", "copy") else
                                   "layout" if arm == "adversarial" else ""))
                self.profile(line, s, arm, read(f/"progress.json"), info["decisions"], "reward")
            if living:
                self.rival(line, s, "layout", base/f"rival-{s}", who)
        if living:
            for split in ("fit", "practice", "test"):
                for p in read(base/"bank"/f"{split}.json")["shards"]:
                    m = read(base/"bank"/p["file"])
                    self.trials(line+"-menu-"+split, m["races"], m["commands"], m["seconds"])
        for r in d["records"]:
            self.trials(line+"-panel", len(r["rows"]), r["commands"], r["elapsed"],
                        r["replay"], r["audit"])
            self.trials(line+"-rechecks", int(r["audit"] > 0))

    def runner(self, d, line):
        b = d["body"]
        step = 2400 if b == "cat" else 3000
        for seed in d["blocks"]:
            s = str(seed)
            folder = root()/"running"/b/s
            choice = d["choices"][s]
            age = choice["chosen"]
            for m in choice["ranked"]:
                self.selection.append(dict(line=line, block=seed, picked=age == m["age"],
                    **{k: m.get(k, "") for k in ("age", "actor", "distance", "earth", "reach3",
                                                  "reach11", "home", "changes", "spread")}))
            for a, m in d["runs"][s].items():
                if m.get("reused"):
                    self.record(line, seed, a, "Archived Earth", m["samples"], 0, 0, m["actor"],
                                0., start=m["init"], kind="reference")
                    continue
                child = a in FORK
                rec = m["totals"]
                self.record(line, seed, a, ("T6 at "+str(age)) if child else "",
                            age*step if child else 0, m["samples"], m["optimizer_steps"],
                            m["actor"], rec["elapsed_s"], start=m["init"], cost=m["samples"],
                            optimizer_s=rec["optimizer_s"], guide="state" if a == "T8" else "")
                track = root()/"motor"/b/f"{s}-{a}"
                steps = []
                for f in sorted(track.glob("block-????/complete.json")):
                    for name, digest in read(f)["files"].items():
                        assert sha(f.parent/name) == digest
                    steps.extend(read(f.parent/"updates.json"))
                assert len(steps)*step == m["samples"]
                self.profile(line, seed, a, steps, m["samples"], "reward")
            for fp in (folder/"choice").glob("*-*.json"):
                p = read(fp)
                self.trials(line+"-"+p["split"], p["races"], p["commands"], p["seconds"])
            for fp in [*(folder/"choice").glob("age-*/dev.json"), *(folder/"bank").glob("*.json")]:
                p = read(fp)
                if "shards" in p:
                    for z in p["shards"]:
                        self.trials(line+"-table-"+p["split"], z["races"], z["commands"], z["seconds"])
            if age:
                for mode in ("state", "clock"):
                    self.rival(line, seed, mode, folder/mode, f"T6 at {age}")
                self.trials(line+"-rechecks", 12, audit=d["opponent"][s]["audit"])
            # 'parent' can be a reference to the identical final T6 score receipt.
            seen = set()
            for r in d["records"]:
                if r["seed"] != seed or r["digest"] in seen:
                    continue
                self.trials(line+"-"+r["kind"], r["races"], r["commands"], r["seconds"])
                seen.add(r["digest"])

    def export(self, dest, scope):
        dest.mkdir(exist_ok=True, parents=True)
        write_csv(dest/"histories.csv", self.ledger)
        write_csv(dest/"quarters.csv", self.traces)
        write_csv(dest/"exam-cost.csv", [dict(line=k, **v) for k, v in sorted(self.evaluations.items())])
        if self.selection:
            write_csv(dest/"ages.csv", self.selection)
        bill = {}
        for which in ("motor", "opponent"):
            tab = [q for q in self.ledger if q["kind"] == which]
            bill[which] = dict(fits=len(tab), **{v: sum(q[v] for q in tab)
                         for v in ("charged_decisions", "optimizer", "replay_commands", "fit_s")})
        bill["exam"] = {k: sum(r[k] for r in self.evaluations.values())
                        for k in next(iter(self.evaluations.values()))}
        if set(scope) == set(COHORTS):
            assert bill["motor"]["charged_decisions"] <= 125613888
            assert bill["exam"]["cases"] <= 175000  # reserve engineering and playback checks
        save(dest/"bill.json", bill)
        print(json.dumps(bill, sort_keys=True))


def report(dest, scope):
    book = Accounts()
    book.screens()
    for name in scope:
        payload = unpack(HOME/"scores", name)
        if payload["study"] == "running":
            book.runner(payload, name)
        else:
            book.hurdle(payload, name)
    book.export(dest, scope)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cohort", action="append", choices=COHORTS)
    a = p.parse_args()
    report(a.folder, a.cohort or COHORTS)
