"""An export roster is a view over sealed local records. No training data are rewritten."""

from collections import defaultdict

from critic_matrix import design as d
from finish_line import data
from fixed_race.study import hpo_roster
from tier1.common import sha

from . import store as s
from .scoring import SPOTS, course, diagnostic

PARENTS = ["Fast", "Living2", "Mix2"]
DISPLAY = {
    "Fast": "Fast Living",
    "Living2": "Living2",
    "Mix2": "Mix2",
    "Living": "Living",
    "Mix2B": "Mix2-B",
}
GRID = list(d.GRID)
SEEDS = list(d.core.SEEDS)


def actor_id(record):
    # Include the native adapter, normalization and residual base. Aliases share an export.
    return s.digest(
        ([record.get("legacy_clock")] if record.get("legacy_clock") else [])
        + [
            record["checksum"],
            record["body"],
            record["schema"],
            record.get("view"),
            record.get("recipe"),
            record.get("activation"),
            record.get("residual"),
            (record.get("parent") or {}).get("checksum") if record.get("residual") else None,
        ]
    )


def public(i, r):
    return dict(
        id=i,
        name=r["name"],
        sha=r["checksum"],
        identity=actor_id(r),
        body=r["body"],
        age=r.get("age"),
        seed=r.get("seed"),
        group=r["group"],
        career=r.get("career", r["name"]),
        method=r.get("method", r["group"]),
    )


def histories():
    for key in ["walker1", "walker3", "Blitz", "Atlas", "Jolt"]:
        base = s.HOME / "olympics_live/development20" / key
        cfg = s.read(base / "config.json")
        walker = key.startswith("walker")
        assert cfg["label"] == key
        for rnd in range(0, cfg["max_rounds"] + 1, 64):
            p = base / f"{rnd}.pt"
            if not p.exists():
                continue
            age = rnd * cfg["envs"] * cfg["settings"]["n_steps"]
            rec = dict(
                path=str(p),
                name=key,
                group="walker" if walker else "cats",
                method=key,
                seed=cfg["settings"]["seed"],
                sport="running",
                career=key,
                age=age,
                body="biped" if walker else "cat",
                recipe={},
                view="",
                schema="raw-biped" if walker else "tier1",
                checksum=sha(p),
            )
            yield f"{key}-{rnd}", rec


def extra_histories():
    for name in ["earth101", "earth102", "Atlas", "Jolt"]:
        folder = s.HOME / "runs" / name
        cfg = s.read(folder / "config.json")
        for p in sorted(folder.glob("*.pt")):
            if p.stem.isdigit():
                age = int(p.stem) * cfg["n_envs"] * cfg["n_steps"]
                yield (
                    f"original-{name}-{age}",
                    dict(
                        path=str(p),
                        seed=cfg["seed"],
                        group="original",
                        name=name,
                        method=name,
                        career="original-" + name,
                        legacy_clock=256,
                        age=age,
                        body="cat",
                        schema="tier1",
                        sport="running",
                        recipe={},
                        view="",
                        checksum=sha(p),
                    ),
                )
    memory = s.HOME / "memory-release/extras/results/memory"
    for group in ("field", "study"):
        for folder in sorted((memory / group).glob("*-41??")):
            if not (folder / "complete.json").exists():
                continue
            config = s.read(folder / "setup.json")
            run = s.read(folder / "complete.json")
            method = config["arm"]
            assert sum(run["decision_counts"].values()) == 12582912
            for mark, checksum in run["marks"].items():
                path = folder / f"{mark}.pt"
                if not path.is_file():
                    continue
                yield (
                    f"mem-{folder.name}-{mark}",
                    dict(
                        path=str(path),
                        name=folder.name,
                        checksum=checksum,
                        method=method,
                        group="memory",
                        seed=config["seed"],
                        sport="hurdles",
                        view="academy",
                        schema="standard",
                        body="biped",
                        age=int(mark) * 32768,
                        career=folder.name,
                        recipe={},
                    ),
                )


def critics():
    refs = s.read(s.II / "confirmation-lock.json")["records"]
    for i in ("Living", *PARENTS, "Mix2B"):
        rec = refs[d.depth.MIX_B if i == "Mix2B" else i]
        yield (
            i,
            rec,
            dict(name=DISPLAY[i], parent=i, age=0, seed=None, career=i, group="frozen", width=0),
        )
    for run in d.ALL:
        p, w, seed = run
        src = s.III if run in d.NEW else s.II
        for age in GRID:
            if not (src / "rungs" / f"{age}.json").exists():
                continue
            name = d.LABEL(run, age)
            r = d.record(s.III, run, age)
            yield (
                name,
                r,
                dict(
                    name=f"{DISPLAY[p]} · {w} · {seed}",
                    parent=p,
                    group="critic",
                    width=w,
                    study="III" if src == s.III else "II",
                ),
            )


def selected():
    result = {}
    for label, base in [("II", s.II), ("III", s.III)]:
        lock = base / "confirmation-lock.json"
        if lock.is_file():
            seal = s.read(lock)
            assert seal["selection"] == sha(base / "selection.json")
            saved = s.read(base / "selection.json")
            result[label] = {k: list(saved[k].values()) for k in ("selected", "nominees")}
    return result


def load():
    entries = {}

    def add(i, r, **more):
        entries[i] = (r, dict(public(i, r), **more))

    for i, r in histories():
        add(i, r)
    for i, r in extra_histories():
        add(i, r)
    for i, r, m in critics():
        add(i, r, **m)
    reg = s.read(s.FX / "registration.json")
    for event, ids in reg["anchors"].items():
        for i in ids:
            r = reg["roster"][i]
            add(i, r, event=event)
    # Include the archive's recorded demonstrations, keeping the original reader version separate.
    for path in (s.FX / "primary/demo").glob("*/*.json"):
        if path.stem in reg["roster"]:
            add("demo-" + path.stem, reg["roster"][path.stem], event=path.parent.name, group="demo")
    for i, r in reg["roster"].items():
        if r["name"] in ("Jolt", "Atlas", "cat-running 67112-T8", "memory.sequential.4114@384"):
            add(i, r, event=r["body"] + ("-running" if r["body"] == "cat" else "-hurdles"))
    hpo, _ = hpo_roster(data.HP, {})
    for k, r in hpo.items():
        if r["group"] in ("hpo-running", "hpo-hurdle"):
            add("h-" + k, r, event="biped-" + r["sport"])
    return entries


def spec(i, entry, c):
    r, m = entry
    return dict(id=i, record=r, identity=m["identity"], course=c)


def playlist(con, key, title, mode, entries, items, priority, **meta):
    rows = []
    con.execute("DELETE FROM refs WHERE name=?", (key,))
    for i, c in items:
        ident = s.enqueue(con, key, spec(i, entries[i], c), priority)
        rows.append([i, ident])
    if not rows:
        return
    data = dict(key=key, title=title, mode=mode, rows=rows, **meta)
    con.execute("INSERT OR REPLACE INTO lists VALUES (?,?)", (key, s.dump(data)))


def publish(entries, scale=False):
    s.init()

    def series(key, title, mode, ids, c, p=20, **meta):
        playlist(con, key, title, mode, entries, [(i, c) for i in ids], p, **meta)

    with s.db() as con:
        con.execute("BEGIN IMMEDIATE")
        for x in SPOTS:
            series(
                "gap" + str(x),
                f"Living duel · {x:g} m",
                "lab",
                ["Living", "Fast"],
                diagnostic(x),
                1,
                spot=x,
            )
        for group, title, body in [
            ("walker", "Learning to walk", "biped"),
            ("cats", "Three ways to learn", "cat"),
        ]:
            ids = [i for i, (_, r) in entries.items() if r["group"] == group]
            for tier in ("nominal", "ordinary", "hard"):
                series(
                    group + tier,
                    title + " · " + tier,
                    "evo",
                    ids,
                    course(body, "running", 1, tier),
                    2 if tier == "nominal" else 12,
                    history=group,
                )
        original = [i for i, (_, r) in entries.items() if r["group"] == "original"]
        for tier in ("nominal", "ordinary"):
            series(
                "original" + tier,
                "First Cat pilots · " + tier,
                "evo",
                original,
                course("cat", "running", 1, tier),
                14,
                history="original",
            )
        memory = {i: r for i, (_, r) in entries.items() if r["group"] == "memory"}
        if memory:
            c = course("biped", "hurdles", 1, "ordinary")

            def matched(name, ids, priority):
                marks = defaultdict(set)
                for i in ids:
                    marks[memory[i]["career"]].add(memory[i]["age"])
                common = set.intersection(*marks.values())
                eligible = [i for i in ids if memory[i]["age"] in common]
                eligible.sort(key=lambda i: (memory[i]["age"], i))
                series(
                    "mem" + name,
                    name + " · " + str(len(marks)) + " careers",
                    "evo",
                    eligible,
                    c,
                    priority,
                    history="memory",
                )

            matched("Academy", list(memory), 13)
            for arm in sorted({r["method"] for r in memory.values()}):
                matched(arm, [i for i, r in memory.items() if r["method"] == arm], 15)
            if scale:
                one = {}
                for i, r in memory.items():
                    one.setdefault(r["identity"], i)
                series("careercloud", "Academy · distinct checkpoints", "lab", list(one.values()), c, 18)
        grid = [i for i, (_, r) in entries.items() if r["group"] == "critic"]
        for n in (1, 2):
            for tier in ("ordinary", "hard", "nominal"):
                c = course("biped", "hurdles", n, tier)
                main = tier == "ordinary" and n == 1
                # Make a complete matched race available ahead of full career exports.
                if main:
                    for i in grid:
                        if entries[i][1]["age"] in (d.HALF, d.END):
                            s.enqueue(con, "width1ordinary", spec(i, entries[i], c), 3)
                series(
                    "width" + str(n) + tier,
                    f"{24 * n} m · {tier}",
                    "crit",
                    [*PARENTS, "Living", "Mix2B"] + grid,
                    c,
                    5 if main else (10 if tier != "nominal" else 25),
                    history="critic",
                )
                for body in ("biped", "cat"):
                    for sport in ("running", "hurdles"):
                        event = f"{body}-{sport}"
                        ids = [
                            i
                            for i, (_, r) in entries.items()
                            if r.get("event") == event and not r["group"].startswith(("hpo-", "demo"))
                        ]
                        if event == "biped-hurdles":
                            ids += ["Living", *PARENTS, "Mix2B"]
                        series(
                            f"{event}-{n}-{tier}",
                            f"{body.title()} {sport} · {n * lengths_for(event)} m · {tier}",
                            "lab",
                            ids,
                            course(body, sport, n, tier),
                            4 if n == 1 else 7,
                        )
        for sport, ages in [
            ("hurdles", [3145728, 6291456, 12582912, 25165824]),
            ("running", [3000000, 6000000, 9000000, 18000000]),
        ]:
            available = defaultdict(set)
            for i, (_, r) in entries.items():
                if r.get("event") == "biped-" + sport and i.startswith("h-"):
                    available[r["career"]].add(r["age"])
            for depth in (2, 4):
                ids = [
                    i
                    for i, (_, r) in entries.items()
                    if i.startswith("h-")
                    and r["age"] in ages[:depth]
                    and set(ages[:depth]) <= available.get(r["career"], set())
                ]
                c = course("biped", sport, 1, "ordinary")
                series(
                    "pop" + sport + str(depth),
                    f"HPO · {sport} · {depth} ages",
                    "evo",
                    ids,
                    c,
                    9,
                    history="population",
                )
                if depth == 2:
                    series("cloud" + sport, f"All checkpoints · {sport}", "lab", ids, c, 11)
        # One physical layout for the whole crowd. Only reset keys differ.
        for count in [4, 40] if scale else [4]:
            ids = [i for i in grid if entries[i][1]["age"] == d.END]
            layout = course("biped", "hurdles", 1, "hard", 40)
            items = [(i, dict(layout, key=layout["key"] + k)) for k in range(count) for i in ids]
            playlist(
                con,
                "repeat" + str(count),
                f"Critics × {count} starts · hard",
                "lab",
                entries,
                items,
                8 if count == 4 else 35,
                repeated=count,
            )
    s.atomic(s.LOCAL / "actors.json", s.dump(entries).encode())


def lengths_for(event):
    return {"biped-running": 50, "biped-hurdles": 24, "cat-running": 110, "cat-hurdles": 80}[event]
