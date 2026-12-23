"""Decide eligibility on development starts only. No final measurements here."""
import argparse
from time import monotonic
import numpy as np
import torch

from tier1.common import HERE, historical, read, rows, save, sha, root, write_csv
from tier1.obstacles import courses, source_actor, card, menu, ordinary, race


def viable(row):
    return (min(row["legal"]) >= 2 and .2 <= row["fraction"] <= .92
            and row["mixed"] >= 4 and row["opportunities"] >= 22)


def select(trials):
    allowed = [r for r in trials if viable(r)]
    return min(allowed, key=lambda r: (-r["mixed"], abs(r["fraction"]-.55), r["index"]),
               default=None)


def calibrate(body):
    start = monotonic()
    d = root()/"living"/body/"calibration"
    d.mkdir(parents=True, exist_ok=True)
    records = []
    winner = None
    calls = commands = 0
    for who in (("vault", "gauge") if body == "cat" else ("spring",)):
        path, cfg = source_actor(who), card(who)["cfg"]
        trials = []
        for candidates in (range(6), range(6, 9)):
            for index in candidates:
                f = d/f"{who}-{index}.json"
                if not f.exists():
                    results = []
                    for k in range(6420000, 6420024):
                        outcomes, _ = menu(body, path, cfg, k, index, check=(k == 6420000))
                        results.extend(outcomes)
                    save(f, results)
                results = read(f)
                calls += len(results)
                commands += sum(r["commands"] for r in results)
                a = np.array([r["legal"] for r in results]).reshape(24, 6)
                row = dict(body=body, parent=who, sha=sha(path), index=index, file=sha(f),
                           legal=a.sum(0).tolist(), fraction=float(a.mean()),
                           mixed=int((np.ptp(a, axis=1) > 0).sum()),
                           opportunities=sum(r["reached"] for r in results[::6]))
                row["eligible"] = viable(row)
                trials.append(row)
                print(row, flush=True)
            winner = select(trials)
            if winner:
                break
        records.extend(trials)
        if winner:
            break
    save(d/"decision.json", dict(selected=winner, screened=records, races=calls, commands=commands,
                                  seconds=monotonic()-start, rules=sha(HERE/"HURDLES.md"),
                                  code=sha(__file__), engine=sha(HERE/"obstacles.py")))


def selected(body):
    return read(root()/"living"/body/"calibration/decision.json")["selected"]


def eligible():
    trials = rows(HERE/"evidence/prior_fits.csv")
    keep = []
    for r in trials:
        if r["task"] != "cat":
            continue
        path = historical()/"extras/results"/r["trial"]
        assert sha(path/"config.json") == r["config"]
        cfg = read(path/"config.json")["cfg"]
        if "height_reference" in cfg and not cfg.get("blind") and int(r["repeat"]) == 1:
            keep.append((r, cfg, path))
    assert len(keep) == 10
    def rank(item):
        name = item[0]["trial"]
        return ({"flying/gauge": 0, "flying/repeat": 1}.get(name, 2), name)
    return sorted(keep, key=rank)


def screen():
    start = monotonic()
    out = root()/"sd1/screen"
    out.mkdir(parents=True, exist_ok=True)
    rows, count, commands = [], 0, 0
    for rec, cfg, folder in eligible():
        name, end = rec["trial"], cfg["rounds"]
        step = int(rec["decisions"])//end
        ages = sorted(int(f.stem) for f in folder.glob("*.pt"))
        assert ages[-1] == end and sha(folder/f"{end}.pt") == rec["final"]

        def panel(age, confirm=False):
            nonlocal count, commands
            path = folder/f"{age}.pt"
            label = "check" if confirm else "discovery"
            fp = out/f"{name.replace('/', '-')}-{age}-{label}.json"
            if not fp.exists():
                w = torch.load(path, weights_only=True)
                assert w["mlp_extractor.policy_net.0.weight"].shape == (64, 73)
                assert w["log_std"].shape == (6,)
                keys = range(6470000, 6470024) if confirm else range(6460000, 6460016)
                races = [dict(key=k, **race("cat", path, cfg, k, ordinary("cat", k), check=k==keys.start))
                         for k in keys]
                save(fp, dict(path=path.name, hash=sha(path), trial=name, records=races))
            data = read(fp)
            assert data["hash"] == sha(path)
            count += len(data["records"])
            commands += sum(r["commands"] for r in data["records"])
            return dict(age=age, cumulative=int(rec["total"])-(end-age)*step, hash=data["hash"],
                        record=sha(fp), legal=sum(r["legal"] for r in data["records"]))

        scores = [panel(i) for i in ages]
        candidate = min((item for item in scores if item["age"] <= end-256),
                        key=lambda item: (-item["legal"], item["age"]))
        old, recent = candidate["legal"], scores[-1]["legal"]
        teacher = student = None
        passed = False
        if old >= 8 and old-recent >= 4:
            teacher, student = panel(candidate["age"], True), panel(end, True)
            passed = teacher["legal"] >= 12 and teacher["legal"]-student["legal"] >= 4
        row = dict(trial=name, config=rec["config"], stage_parent=rec["parent"], ages=scores,
                   nominated=candidate["age"], early=teacher, late=student, eligible=passed)
        rows.append(row)
        print(name, old, recent, passed, flush=True)
    save(out/"decision.json", dict(selected=next((r for r in rows if r["eligible"]), None),
                                   screened=rows, races=count, commands=commands,
                                   seconds=monotonic()-start, rules=sha(HERE/"HURDLES.md"),
                                   code=sha(__file__), engine=sha(HERE/"obstacles.py")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cat", "biped", "screen"))
    task = parser.parse_args().task
    if task == "screen":
        screen()
    else:
        calibrate(task)
