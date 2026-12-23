"""Create public review records from sealed inputs. The full trace hashes stay in the research archive."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from . import catalog, controls, courses as c, pipeline as p, preflight, priority, replication, restore
from .files import OUT, HERE, MEM, SOURCE, WORK, data, dump, install, read, sha, table

SHORT = 20


def mirror(src, dst):
    install(dst, src.read_bytes())
    assert sha(src) == sha(dst)


def compact(records, refs):
    for r in records:
        uid = r["actor"]
        refs[uid].update(bytes.fromhex(r["actions"] + r["trace"]))
        yield {
            k: v if k != "actor" else uid[:SHORT] for k, v in r.items() if k not in ("actions", "trace")
        }


def attempts(where, ns, phase, actors):
    paths = {}
    for _, a, path, keys in p.jobs_for(ns, phase, actors):
        key = str(path.relative_to(OUT / "trials" / ns))
        paths[key] = sha(path)
    refs = {a: hashlib.sha256() for a in actors}
    table(where / (phase + ".csv.gz"), compact(p.collect(ns, phase, actors), refs))
    return paths, [
        dict(phase=phase, actor=k, trace_actions=h.hexdigest()) for k, h in sorted(refs.items())
    ]


def collect(where):
    ns = p.namespace()
    inventory, entries, curves = [], [], []
    wide = defaultdict(dict)
    check = {}
    counts = []
    seal = {}

    def audit(block, phase, actors):
        r = p.recorded(block, phase, actors, ns)
        counts.append(
            dict(
                block=block, phase=phase, actors=len(actors), attempts=r["rows"], commands=r["decisions"]
            )
        )
        for k, v in r["shards"].items():
            assert check.setdefault(k, v) == v
        wide[phase].update(actors)

    for name in p.PLAN:
        dossier = catalog.inventory(p.PLAN[name])
        inventory.extend(dossier)
        roles = p.locked(name, ns)
        entries.extend(roles)
        folder = OUT / "locks" / ns / name
        seal[name] = read(folder / "selection.json")
        curves.extend(data(folder / "curves.csv"))
        audit(name, "validation", p.unique(a for a in dossier if int(a["searchable"])))
        audit(name, "final", p.unique(roles))
    audit("controls", "noise", p.stochastic(ns))
    assert len({(r["run"], r["mark"]) for r in inventory}) == len(inventory)
    short = {v["actor"][:SHORT]: v["actor"] for v in inventory}
    assert len(short) == len(p.unique(inventory))
    table(where / "inventory.csv.gz", inventory)
    table(where / "participants.csv.gz", entries)
    table(where / "curves.csv", curves)
    table(where / "batches.csv", counts)
    dump(where / "selection.json", seal)
    proofs, stamps = {}, []
    for phase, actors in wide.items():
        hashes, rows = attempts(where, ns, phase, actors)
        proofs.update(hashes)
        stamps.extend(rows)
    assert proofs == check
    table(where / "traces.csv.gz", stamps)
    table(where / "shards.csv.gz", [dict(file=k, sha256=v) for k, v in sorted(check.items())])
    for name in ("validation", "confirm", "final"):
        mirror(OUT / "fingerprints" / (name + ".csv"), where / ("physics-" + name + ".csv"))
    for part in ("academy", "specialist"):
        list(replication.selected(part))
        for suffix in (".csv", ".json"):
            mirror(replication.SCREEN / (part + suffix), where / ("screen-" + part + suffix))
    for f in ("ancestry.csv", "recount.json", "roots.json", "walkers.csv"):
        mirror(OUT / "historical" / f, where / f)
    d = OUT / "checks" / p.digest(preflight.code())
    for f in ("development.csv", "probes.csv", "seal.json"):
        mirror(d / f, where / f)
    evaluation_costs(where, ns)
    return ns


def evaluation_costs(where, ns):
    seen = set()
    ledger = []
    source = OUT / "costs" / ns
    for f in sorted(source.glob("*.jsonl")):
        docs = [json.loads(r) for r in f.read_text().splitlines()]
        # A second reference to the same content-addressed shard is not fresh simulation.
        unique = Counter()
        for path, digest, n, steps, cpu, wall, retry in docs:
            if path not in seen:
                unique["attempts"] += n
                unique["commands"] += steps
                seen.add(path)
        ledger.append(
            dict(
                batch=f.stem,
                shard_visits=len(docs),
                requested=sum(v[2] for v in docs),
                requested_commands=sum(v[3] for v in docs),
                new_paths_lexical=unique["attempts"],
                distinct_commands_lexical=unique["commands"],
                worker_cpu_s=round(sum(v[4] for v in docs), 3),
                last_elapsed_s=docs[-1][5],
                retries=sum(d[6] > 0 for d in docs),
            )
        )
    table(where / "simulation_cost.csv", ledger)


def training_costs(where):
    # Full receipts, including paired streams, remain available to auditors.
    rows = []
    progress = []
    for f in sorted(controls.LOCAL.glob("*/*/receipt.json")):
        v = read(f)
        m = controls.receipt(v["group"], v["mode"], v["seed"])
        assert v == m
        row = dict(
            group=v["group"],
            mode=v["mode"],
            seed=v["seed"],
            steps=v["steps"],
            updates=v["updates"],
            queries=v["queries"],
            cpu=v["cpu"],
            wall=v["wall"],
            start=v["start"],
            teacher=v["teacher"],
            before=v["before"]["actor"],
            critic=v["before"]["critic"],
            adam=v["before"]["optimizer_steps"],
            after=v["after"]["actor"],
            actor_file=v["actor"],
            rng=v["rng"],
            first=v["stream"],
            proof=sha(f),
            code=v["code"],
            settings=json.dumps(v["settings"], sort_keys=True),
        )
        rows.append(row)
        if v["log"]:
            file = f.parent / "log.csv"
            assert sha(file) == v["log"]
            progress.extend(
                dict(group=v["group"], method=v["mode"], seed=v["seed"], **r) for r in data(file)
            )
    assert len(rows) == 1 + 32 + sum(len(replication.jobs(name)) for name in ("academy", "specialist"))
    table(where / "continuations.csv", rows)
    table(where / "continuation_progress.csv.gz", progress)
    phases = []
    for tag in ("historical", *restore.CAREERS):
        steps = 0 if tag != "historical" else 8650752
        prev = ""
        for i in range(5 if tag == "historical" else 0, 6):
            file = restore.ROOT / str(tag) / f"phase-{i}.json"
            v = read(file)
            folder = restore.ready(tag, i)
            if tag != "historical":
                assert v["parent"] == prev and v["recipe"]["seed"] == 10 * tag + i
            end = v["checkpoints"][str(v["stop"]) + ".pt"]
            phases.append(
                dict(
                    history=tag,
                    phase=i,
                    stage=v["stage"],
                    seed=v["recipe"]["seed"],
                    parent=v["parent"],
                    first=sha(folder / "0.pt"),
                    stop=v["stop"],
                    last=end,
                    steps=v["steps"],
                    updates=v["optimizer_steps"],
                    inherited=steps,
                    total=steps + v["steps"],
                    log=v["log"],
                    cpu=v["cpu"],
                    wall=v["wall"],
                    trainer=v["trainer"],
                    code=v["code"],
                    attempt=v["attempt"],
                    receipt=sha(file),
                )
            )
            prev = end
            steps += v["steps"]
        assert steps == 15990784
    table(where / "career_phases.csv", phases)
    recipes = {}
    for name, _ in restore.CHAIN:
        v = read(SOURCE / name / "config.json")
        recipes[name] = dict(cfg=v["cfg"], ppo=v["args"], parent=v["parent"])
    assert "/home/" not in str(recipes)
    dump(where / "recipes.json", recipes)
    # The registered time study remains separate from unpadded implementation.
    timing = MEM / "memory/evidence/pilots/overhead.json"
    mirror(timing, where / "padded_control.json")
    pace = []
    for item in data(where / "inventory.csv.gz"):
        group = item["group"]
        if group not in ("memory", "double") or int(item["mark"]) not in (384, 768):
            continue
        if (group == "double") != (int(item["mark"]) == 768):
            continue
        file = WORK / item["origin"]
        doc = read(file.parent / "complete.json")
        assert doc["marks"][item["mark"]] == sha(file)
        pace.append(
            dict(
                run=item["run"],
                group=group,
                method=item["method"],
                seed=item["seed"],
                decisions=item["decisions"],
                target=item["target"],
                optimizer=item["updates"],
                cpu=doc["cpu"],
                wall=doc["seconds"],
                teacher_s=doc["teacher_seconds"],
                exposed=json.dumps(doc.get("counts", doc.get("decision_counts")), sort_keys=True),
                receipt=sha(file.parent / "complete.json"),
            )
        )
    assert len(pace) == 136
    table(where / "duration.csv", pace)


def main(where):
    priority.guard()
    where.mkdir(exist_ok=True, parents=True)
    assert not (where / "manifest.json").exists()
    ns = collect(where)
    training_costs(where)
    files = {p.name: sha(p) for p in sorted(where.iterdir()) if p.is_file()}
    dump(
        where / "manifest.json",
        dict(
            protocol=c.verify(),
            namespace=ns,
            rules=preflight.verify(),
            implementation={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
            files=files,
        ),
    )
    print("Review package", len(files), ns, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
