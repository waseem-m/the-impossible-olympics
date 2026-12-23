"""Read-only reconciliation with the research archive. Never opens a protected start bank."""
import argparse
from collections import Counter
from statistics import median

import torch
from tier1.common import (EXTRAS, SEEDS, historical, of_state, read, rows, save, sha,
                          uri, versions, write_csv)


def cat_archive():
    import arena
    assert arena.DEFAULT == (.4, .25, .35)
    for a, b in (("core/arena.py", "core/arena.py"), ("live/race20.py", "live/race20.py"),
                 ("live/actors.py", "live/actors.py")):
        assert sha(historical()/"finals"/a) == sha(EXTRAS/b), a
    result = {}
    for seed in SEEDS["cat"]:
        for camp in ("Blitz", "Atlas", "Jolt"):
            label = f"{seed}_{camp}"
            folder = uri(label)
            config = read(folder/"config.json")
            done = read(folder/"done.json")
            assert (config["seed"], config["camp"], done["rounds"], done["steps"]) == (
                seed, camp, 2048, 4915200)
            rounds = rows(folder/"metrics.csv")
            assert len(rounds) == 2048 and int(rounds[-1]["steps"]) == done["steps"]
            assert all(float(r["rate"]) == .0003 - .00027*max(0., (i-512)/1536)
                       for i, r in enumerate(rounds, 1))
            for epoch, expected in ((0, config["init"]), (2048, done["final"])):
                state = torch.load(folder/f"{epoch}.pt", weights_only=True)
                assert of_state(state) == expected
                for net in ("policy", "value"):
                    first = state[f"mlp_extractor.{net}_net.0.weight"]
                    assert first.shape == (64, 21)
                    if not epoch or camp == "Blitz":
                        assert not first[:, 17:20].any()
            if camp != "Blitz":
                other = result[f"{seed}_Blitz"]
                assert (config["init"], done["poses"], config["settings"]) == (
                    other["init"], other["poses"], other["settings"])
            result[label] = dict(**done, init=config["init"], settings=config["settings"],
                                 checkpoints={f.stem: sha(f) for f in sorted(folder.glob("*.pt"))},
                                 metrics=sha(folder/"metrics.csv"), config=sha(folder/"config.json"))
    return result


def ledger():
    src = historical()/"extras/results"
    ledger = EXTRAS/"results/ledger/cost.csv"
    assert sha(ledger) == read(src/"ledger/training.json")["csv"] == sha(src/"ledger/cost.csv")
    known, groups = [], {}
    for r in rows(ledger):
        task, name, epoch = r["task"], r["trial"], r["rounds"]
        folder = src/name
        cfg = read(folder/"config.json")["cfg"]
        end = read(folder/"done.json")
        ckpt = folder/f"{epoch}.pt"
        assert int(r["decisions"]) == end["steps"] and int(epoch) == cfg["rounds"], name
        assert sha(ckpt) == end["final"] == r["final_sha256"], name
        groups.setdefault(task, []).append(float(r["steps_per_second"]))
        known.append(dict(trial=name, task=task, parent=r["parent"], seed=r["seed"],
                          decisions=r["decisions"], total=r["ancestry_decisions"],
                          announced=int(cfg.get("alert", False)), init=cfg.get("init", ""),
                          repeat=cfg.get("hold", 1), config=sha(folder/"config.json"),
                          receipt=sha(folder/"done.json"), final=sha(ckpt)))
    assert len(known) == 342
    times = {k: dict(n=len(x), median=median(x), low=min(x), high=max(x)) for k, x in groups.items()}
    return known, times


def audit():
    folder = EXTRAS/"live/specialists"
    runners = read(folder/"roster.json")["runners"]
    deployed = {}
    for r in runners.values():
        if r["name"] not in ("Spring", "Gauge", "Vault", "Switch"):
            continue
        name = r["source"]
        path = historical()/"extras/results"/(name+".pt")
        weight = folder/r["file"]
        assert sha(path) == sha(weight) == weight.stem
        w = torch.load(weight, weights_only=True)
        deployed[r["name"]] = dict(source=name, sha256=weight.stem,
                                   width=w["mlp_extractor.policy_net.0.weight"].shape[1],
                                   alert=bool(r["cfg"].get("alert")), task=r["cfg"]["task"])
    standard = EXTRAS/"standard/evidence/records"
    manifest = read(standard/"manifest.json")
    for k, v in manifest["files"].items():
        assert sha(standard/k) == v, k
    old = historical()/"standards-local"
    core = read(old/"core-verified.json")
    assert core["namespace"] == manifest["namespace"] and core["final_rows"] == 779*288
    assert read(old/"closeout.json")["status"].startswith("P0–P5 and physics closed")
    assert (old/"repro-paper.exit").read_text().strip() == "0"
    known, rates = ledger()
    raw = cat_archive()
    proof = dict(versions=versions(), rates=rates, running=raw, specialists=deployed,
                 physic_recipes=dict(Counter("warning" if x["announced"] else
                    ("inherited" if x["init"] else "fresh") for x in known if x["task"]=="physics")),
                 standard=dict(namespace=core["namespace"], manifest=sha(standard/"manifest.json"),
                               released_files=len(manifest["files"]), core=sha(old/"core-verified.json"),
                               closed=sha(old/"closeout.json"), public_reproduction_exit=0))
    return known, proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    trials, proof = audit()
    print(proof["rates"], proof["specialists"], proof["physic_recipes"])
    if a.record:
        target = EXTRAS/"tier1/evidence"
        write_csv(target/"prior_fits.csv", trials)
        save(target/"audit.json", proof)
    else:
        assert proof == read(EXTRAS/"tier1/evidence/audit.json")
