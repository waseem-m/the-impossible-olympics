"""One-way adjudication. No fitting function reads the new final score directories."""
import argparse
from time import monotonic

from actors import actor
import numpy as np
from tier1 import rivals as rv, sprint
from tier1.obstacles import Track, courses, card, source_actor, race, ordinary, PANEL
from tier1.refinement import PRACTICE, RECOVERY, PUPILS, Lesson, recovery_source, sd1, trained
from tier1.common import HERE, SEEDS, FORK, root, read, save, sha, stamp


def resolve(body, arm, seed):
    if arm in (*RECOVERY, "late", "early"):
        entry = sd1()
        if not entry:
            return
        cfg, early, late = recovery_source(entry)
        path = {"late": late, "early": early}.get(arm)
        return cfg, path or trained(body, arm, seed), root()/"sd1"
    entry = rv.selected(body)
    if not entry:
        return
    name = entry["parent"]
    path = source_actor(name) if arm == "parent" else trained(body, arm, seed)
    return card(name)["cfg"], path, rv.living(body)


def seal(body, study):
    """All primary pairs in a cohort are immutable before opening their challenge."""
    if study == "sd1":
        if sd1() is None:
            return
        group, methods = PUPILS, RECOVERY
        d = root()/"sd1"
    elif study == "living":
        if not rv.selected(body):
            return
        group, methods = rv.group(body), PRACTICE
        d = rv.living(body)
    else:
        raise ValueError(study)
    arms = {}
    for s in group:
        met = [read(rv_path.parent/"done.json") for rv_path in
               [trained(body, arm, s) for arm in methods]]
        for field in ("start", "parent", "seed", "decisions", "steps", "settings"):
            assert all(m[field] == met[0][field] for m in met)
        if study == "sd1":
            assert len({m["stream"] for m in met}) == 1
        for item in met:
            arms[f"{s}-{item['method']}"] = item["actor"]
        if study == "living":
            arms[f"{s}-rival"] = sha(rv.opponent(body, s, "layout")/"policy.pt")
    if not (d/"sealed.json").exists():
        save(d/"sealed.json", dict(actors=arms, at=stamp(), rules=sha(HERE/"HURDLES.md")))


def attack_track(body, fp, cfg, seed):
    """Replay with the frozen rival responding to this runner's own approach."""
    choice = rv.selected(body)
    rival = rv.Selector(rv.opponent(body, seed, "layout"))
    course = courses(body, choice["index"])
    start, n = rv.LIVING["test"]
    lane = Lesson(body, cfg, seed+10000, 0, "adversarial", choices=course, rival=rival)
    act = actor(fp)
    for key in range(start, start+n):
        lane.prefix, lane.order = [], 0
        lane.id, lane.key, lane.pending = key, key, True
        o = lane.space.begin(key, course[0])
        while True:
            o, _, done, _, _ = lane.step(act(o))
            if done:
                break
        grade = lane.finished[-1]
        audit = 0
        if key == start:
            reference = race(body, fp, cfg, key, course[lane.order], check=True)
            for name, value in reference.items():
                assert grade[name] == value
            audit = reference["commands"]
        yield dict(key=key, panel="attacked", choice=lane.order,
                   replay=lane.replayed, audit=audit,
                   **{k: v for k, v in grade.items()
                      if k not in ("key", "long_id", "lane", "episode", "order")})
        lane.replayed = 0


def hurdles(body, arm, seed):
    info = resolve(body, arm, seed)
    if not info:
        return
    cfg, path, d = info
    sealinfo = read(d/"sealed.json")
    if seed:
        assert sealinfo["actors"][f"{seed}-{arm}"] == sha(path)
    target = d/"final"/f"{seed}-{arm}.json"
    if target.exists():
        assert read(target)["actor"] == sha(path)
        return
    start = monotonic()
    rows = []
    for k in range(6410000, 6410096):
        group = []
        for panel in PANEL:
            result = race(body, path, cfg, k, ordinary(body, k, panel), check=(k % 24 == 0))
            group.append(dict(panel=panel, key=k, choice=-1, audit=0, replay=0, **result))
        assert len({r["start"] for r in group}) == 1
        rows.extend(group)
    if arm in PRACTICE:
        rows.extend(attack_track(body, path, cfg, seed))
    save(target, dict(actor=sha(path), elapsed=monotonic()-start, commands=sum(r["commands"] for r in rows),
                      replay=sum(r["replay"] for r in rows), audit=sum(r["audit"] for r in rows),
                      sealed=sha(d/"sealed.json"), arm=arm, body=body, seed=seed, rows=rows))


def layout_test(body):
    entry = rv.selected(body)
    if entry is None:
        return
    d = rv.living(body)
    lock = read(d/"sealed.json")
    rv.obstacle_bank(body, "test")
    data = rv.obstacle_table(body, "test")
    selections = {}
    for seed in rv.group(body):
        f = rv.opponent(body, seed, "layout")
        assert sha(f/"policy.pt") == lock["actors"][f"{seed}-rival"]
        r = read(f/"done.json")
        action = rv.actions(data, rv.Selector(f))
        hand = np.where(data["sensors"][:, 8] < r["median"], 5, 0)
        selections[str(seed)] = dict(learned=action.tolist(), hand=hand.tolist(), fixed=r["fixed"])
    save(d/"challenge.json", dict(actions=selections, test=sha(d/"bank/test.json"), seal=sha(d/"sealed.json")))


def timing_test(body, seed):
    parent = sprint.parent(body, seed)
    if parent is None:
        return
    d = sprint.directory(body, seed)
    methods = {k: sprint.checkpoint(body, k, seed) for k in FORK}
    for mode in ("state", "clock"):
        assert read(d/mode/"done.json")["training"] == sha(d/"bank/fit.json")
    if not (d/"sealed.json").exists():
        save(d/"sealed.json", dict(at=stamp(), parent=sha(parent), state=sha(d/"state/policy.pt"),
                                   clock=sha(d/"clock/policy.pt"),
                                   **{k: sha(f) for k, f in methods.items()}))
    sprint.measure(body, seed, parent, d/"bank", "test")
    table = sprint.table(d/"bank", "test")
    state, clock = rv.Selector(d/"state"), rv.Selector(d/"clock")
    a = rv.actions(table, state)
    choice = rv.actions(table, clock)
    fixed = read(d/"state/done.json")["fixed"]
    assert fixed == read(d/"clock/done.json")["fixed"]
    # A live attack on twelve assigned races must match its potential outcome row.
    runner, e = actor(parent), sprint.Lane(body)
    audit = 0
    for k in range(4):
        for l, event in enumerate(sprint.SINGLE):
            row = sprint.heat(e, runner, int(table["keys"][k]), event, rival=state)
            assert row["onset"] == a[k, l]+3 and row["metres"] == table["scores"][k, l, a[k, l], 0]
            audit += row["commands"]
    if not (d/"challenge.json").exists():
        save(d/"challenge.json", dict(test=sha(d/"bank/test.json"), state=a.tolist(), clock=choice.tolist(),
                                      fixed=fixed, audit=audit, sealed=sha(d/"sealed.json")))
    for name, path in methods.items():
        sprint.cached_panel(body, path, d/"attacked"/(name+".json"), "test", sprint.SINGLE, state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", choices=SEEDS)
    p.add_argument("arm", choices=(*RECOVERY, *PRACTICE, "early", "late", "parent",
                                  "timing", "layout", "seal-living", "seal-sd1"))
    p.add_argument("seed", nargs="?", type=int, default=0)
    a = p.parse_args()
    if a.arm.startswith("seal-"):
        seal(a.body, a.arm[5:])
    elif a.arm == "layout":
        layout_test(a.body)
    elif a.arm == "timing":
        timing_test(a.body, a.seed)
    else:
        hurdles(a.body, a.arm, a.seed)
