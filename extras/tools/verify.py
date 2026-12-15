"""Check the specialist release without training, downloading or writing files.

Run with Python 3.12. The optional --replay flag also needs the project environment.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMES = ("cat", "walk", "pool", "earth", "moon", "ice", "leg", "mix")


def require(ok, description):
    if not ok:
        raise ValueError(f"Check failed for {description}")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matches(root, file, sha):
    path = (root/file).resolve()
    require(path.is_relative_to(root.resolve()) and digest(path) == sha, file)


def table(path):
    with path.open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def dossier(root, lock, full):
    for path, sha in lock["code"].items():
        matches(root, path, sha)
    lessons = root/"results/ledger"
    history = read(lessons/"training.json")
    require(history == lock["ledger"], "training ledger")
    matches(lessons, "cost.csv", history["csv"])
    runs = list(table(lessons/"cost.csv"))
    require(len(set(r["trial"] for r in runs)) == len(runs) == history["attempts"], "training count")
    for key, label in (("samples","decisions"), ("periods","periods")):
        require(sum(int(r[label]) for r in runs) == history[key], label)
    if full:
        for k, info in lock["policies"].items():
            matches(root,info["file"],info["weights"])
        for name, sha in lock["band_files"].items():
            matches(root, f"results/{name}/bands.json", sha)
    folder = root/"live/specialists"
    cast = read(folder/"roster.json")
    require(cast == lock["roster"], "recorded roster")
    for row in cast["runners"].values():
        info = lock["policies"][row["cfg"]["task"]+"/"+row["source"]]
        require(info["weights"] == row["sha256"] and info["cfg"] == row["cfg"], row["source"])
        require(row["file"] == row["sha256"]+".pt", row["source"])
        matches(folder, row["file"], row["sha256"])
    require(set(cast["events"]) == set(GAMES), "eight events")
    for event, names in cast["events"].items():
        require(len(names) == len({cast["runners"][k]["sha256"] for k in names}) == 3, event)
    print(f"Verified {len(lock['code'])} locked files, {len(runs)} training records, "
          f"{history['samples']:,} decisions and {len(cast['runners'])} roster entries.")
    return cast


def rank_value(row):
    role = row["role"]
    if role == "teach":
        hits = sum(int(row[key]) for key in ("actual12","actual26","actual40"))
        gain = int(row["actual40"]) - int(row["under40"])
        eligible = int(gain>0 and float(row["gap_cm"])>0)
        require((int(row["help"]), int(row["eligible"])) == (gain,eligible), "teaching criteria")
        return eligible, int(row["demos"]), hits, gain, int(row["rising"])
    fields = ("jumps","clean","finish","metres") if role == "race" else ("finish","metres","goal")
    return tuple(float(row[k]) for k in fields)


def champion(group, candidates):
    require([r["source"] for r in group]==candidates and len(set(candidates))==len(candidates),
            "candidate order")
    ranked = sorted(group, key=rank_value, reverse=True)
    require([int(r["place"]) for r in ranked]==list(range(1,len(candidates)+1)), "role ranking")
    return ranked[0]["source"]


def selection(root, cast):
    """Recover assigned roles from the published development summaries."""
    folder = root/"results/selection/shortlist"
    card = read(folder/"lineup.json")
    candidates = read(folder/"candidate_plan.json")
    plan = read(root/"design/shortlist.json")
    choice = read(root/"design/choices.json")
    require(card["keys"] == candidates["keys"] == list(range(92301,92349)), "selection starts")
    require(plan == card["plan"] == candidates["sources"], "candidate list")
    matches(root,"design/shortlist.json",candidates["shortlist"])
    matches(folder,"rank.csv",card["hashes"]["rank.csv"])
    matches(root/"results/checks/screens","summary.csv",
            read(root/"results/checks/screens/manifest.json")["sha256"])
    scores = list(table(folder/"rank.csv"))
    require(len(scores)==sum(len(c) for t in plan.values() for c in t.values()),"ranking size")
    for task, roles in plan.items():
        for role, names in roles.items():
            group = [r for r in scores if r["task"]==task and r["role"]==role]
            expected = 48 * (5 if role=="common" else 1)
            require(all(int(r["n"])==expected for r in group),"ranking denominator")
            winner = champion(group, names)
            if task=="physics":
                result = choice["physics"]["all" if role=="common" else "special"][role]
                lane = "all" if role=="common" else role
            else:
                result = choice[task][role]
                lane = choice["broadcast"]["lab"][task] if role=="teach" else task+"Race"
            require(winner==card["roles"][task][role]==result==cast["runners"][lane]["source"],lane)
    pool = [r for r in table(folder.parent/"pool/summary.csv") if r["label"].startswith("lane")]
    require(sorted(r["label"] for r in pool)==[f"lane{i}" for i in range(5)] and
            all(int(r["n"])==24 for r in pool), "swimmer ranking")
    leader = max(pool, key=lambda r:float(r["metres"])-float(r["rms_drift"]))
    require(leader["source"] == cast["runners"]["Surge"]["source"], "swimmer selection")
    print(f"Verified {len(scores)} ranked entries, five swimmers and the assignment of the show athletes.")


def score(row):
    """Check scoring using the split distances and counts written independently of this script."""
    who = (row["event"], row["key"], row.get("source"))
    x = float(row["metres"])
    if row["event"] == "pool":
        require(float(row["root"])-x == float(row["root_bias"]), who)
        require(float(row["rms_drift"]) <= float(row["max_drift"])+1e-12, who)
    elif row["event"] != "cat":
        early, late = ("x15","x17") if row["event"] == "mix" else ("x12","x14")
        require(float(row[late])-float(row[early]) == float(row["post2"]), who)
        require(x == float(row["x20"]), who)
        flag = (int(row["finish"]) and x >= 50 and int(row["changes"]) >= 20 and int(row["late"]) >= 4)
        require(int(row["goal"]) == int(flag), who)
    if row["event"] in ("cat","walk"):
        require(0 <= int(row["jumps"]) <= int(row["clean"]) <= 7-int(row["hits"]), who)
        require(int(row["all_jumps"]) == (int(row["jumps"]) == 7 and int(row["finish"])), who)


def screenings(folder, cast, replay):
    compact = read(folder/"copies.json") if (folder/"copies.json").is_file() else {}
    for event in GAMES:
        key = "race-"+event
        clip = read(folder/(key+".json"))
        sha = clip["sha256"]
        require(clip["name"] == key and clip["fps"] == 50 and clip["frames"] == 1525, key)
        if compact:
            copy = compact[key]
            require(sha == copy["master_sha256"] and copy["frames"] == clip["frames"], key)
            sha = copy["copy_sha256"]
        matches(folder, key+".mp4", sha)
        data = clip["data"]
        t = data["ticket"]
        require((t["event"], t["key"], t["seconds"], t["lab"]) == (event,81001,20,0), key)
        require(data["inputs"] == [] and len(data["results"]) == 3, key)
        for name, row in zip(cast["events"][event], data["results"]):
            model = cast["runners"][name]
            require(row["athlete"] == model["name"] and row["source"] == model["source"]
                    and row["sha256"] == model["sha256"], name)
            require(row["event"] == event and row["key"] == t["key"], name)
            score(row)
        if replay:
            from extra_meet import replay as reproduce
            from extra_play import load_replay
            match = reproduce(load_replay(folder/(key+".mp4")))
            match.close()
            print(f"Reproduced {event} from reset.")
    print("Verified eight race films, all 24 athletes and their score definitions.")


def group_id(r):
    return r["label"], r["level"], r["event"], r["source"], r["key"]


def barriers(folder, starts):
    pending = {group_id(r): [set(), 0, 0, 0] for r in starts}
    require(len(pending) == len(starts), folder)
    layouts = {}
    for b in table(folder/"bars.csv"):
        row = pending[group_id(b)]
        num = int(b["bar"])
        require(num not in row[0] and 1 <= num <= 7, "repeated or invalid obstacle")
        row[0].add(num)
        pos = (b["level"], b["key"], num)
        physical = b["x"], b["height"]
        require(layouts.setdefault(pos,physical) == physical, "mismatched courses")
        hit = int(b["hit"]) >= 0
        clean = not hit and int(b["passed"]) >= 0
        require(clean == int(b["clean"]), "contact or passage")
        jump = int(b["jump"])
        require(jump in (0,1) and (not jump or clean and int(b["stable"]) and float(b["flight"]) >= .08),
                "unsupported jump")
        row[1] += hit
        row[2] += clean
        row[3] += jump
    for r in starts:
        numbers, *counts = pending[group_id(r)]
        require(len(numbers) == 7 and counts == [int(r[k]) for k in ("hits","clean","jumps")], group_id(r))
    return layouts


def comparisons(root, lock):
    total = branches = 0
    keys = list(range(94001,94101))
    require(keys == lock["keys"] and lock["seconds"] == 20, "paired start IDs")
    signature = digest(root/"design/lock.json")
    layouts = {}
    for label, entries in {**lock["fields"], **lock["probes"]}.items():
        folder = root/"results/comparison"/label
        seal = read(folder/"checked.json")
        require(seal["lock"] == signature, label)
        for name, sha in seal["hashes"].items():
            matches(folder, name, sha)
        plan = read(folder/"plan.json")
        require(plan["keys"] == keys and entries == plan["entries"], label)
        if label in lock["fields"]:
            records = list(table(folder/"starts.csv"))
            require(len(records) == plan["rows"], label)
            total += len(records)
            require(len({group_id(r) for r in records}) == len(records), label)
            by_key = Counter(int(r["key"]) for r in records)
            require(set(keys) == set(by_key) and len(set(by_key.values())) == 1, label)
            for r in records:
                score(r)
            if label in ("cat","walk"):
                layouts[label] = barriers(folder, records)
        else:
            counts = Counter()
            for r in table(folder/"branches.csv"):
                require(r["complete"] == "1" and int(r["number"]) == int(label[3:]), label)
                counts[(r["label"], r["task"], r["source"], int(r["key"]))] += 1
            require(counts == Counter({(*e,k): (10 if label == "cue1" else 5)
                                       for e in entries for k in keys}), label)
            branches += counts.total()
    require(layouts["cat"] == layouts["walk"], "same courses for both bodies")
    require((total,branches) == (lock["course_runs"], lock["branch_runs"]), "comparison totals")
    grid = root/"results/height_grid"
    grid_check = read(grid/"done.json")
    for name, sha in grid_check["hashes"].items():
        matches(grid,name,sha)
    require(read(grid/"plan.json")["lock"] == signature, "height grid")
    print(f"Verified {total:,} full races, {branches:,} cue branches,"
          f" and the records of {grid_check['simulations']:,} height tests.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--edition", choices=["github","classroom","research"], required=True)
    p.add_argument("--replay", action="store_true", help="Also run all 24 filmed trajectories from reset")
    args = p.parse_args()
    lock = read(ROOT/"design/lock.json")
    cast = dossier(ROOT, lock, args.edition == "research")
    selection(ROOT,cast)
    github = args.edition == "github"
    screenings(ROOT.parent/"demo/films" if github else ROOT/"films", cast, args.replay)
    if not github:
        comparisons(ROOT, lock)
    print("Verified",args.edition,"edition against",digest(ROOT/"design/lock.json"))


if __name__ == "__main__":
    main()
