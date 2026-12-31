"""Export a sealed, offline replay catalog. No research DB is opened by the player."""

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = Path(os.environ["STADIUM_ENGINE"])
HOME = Path(os.environ["STADIUM_HOME"])
CORRECTION = ROOT / "rl-correction-local/scientific-correction-v2"
ARCHIVE = ROOT / "rl-population-local"
SHARED = Path("/mnt/shared")
BULK = SHARED / "Project_in_RL/rl-stadium/exhibitions-v1"
MOVIES = {
    "Crowd experiment": HERE.parent / "arena_runtime/films/The_Crowd_Experiment.mp4",
    "The comeback": HERE.parent / "teacher/films/The_Comeback.mp4",
    "Biped medley": HERE.parent / "tier1/films/biped-medley.mp4",
    "Cat medley": HERE.parent / "tier1/films/cat-medley.mp4",
    "The timing trap": HERE.parent / "rival/films/The_Timing_Trap.mp4",
    "Cat hurdles": HERE.parent / "tier1/films/cat-field.mp4",
    "Reward hacking on ice": HERE.parents[1] / "finals/stadium/video/loophole.mp4",
    "Atlas races three rewards": HERE.parents[1] / "finals/stadium/video/rewards.mp4",
}


def read(p):
    return json.loads(p.read_bytes())


def dump(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
        default=lambda v: v.item(),
    ).encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def space():
    check(
        SHARED.is_mount()
        and BULK.resolve().is_relative_to(SHARED)
        and shutil.disk_usage(SHARED).free > 26 * 2**30
        and shutil.disk_usage(ROOT).free > 22 * 2**30,
        "Check shared mount and visualization storage reserves",
    )


def verify_sources():
    for path, expected in read(HERE / "bindings.json").items():
        root = ENGINE if path.startswith("engine/") else ROOT / "rival-dev/extras"
        check(
            digest((root / path.split("/", 1)[1]).read_bytes()) == expected, "Version mismatch: " + path
        )


def classify(r):
    return (
        r.get("view") == "academy"
        and r["group"] != "hpo-hurdle"
        or (
            ("academy" in r["name"].lower() or r["name"].lower().startswith("memory."))
            or r["group"] == "memory"
        )
    )


def policy_path(r):
    return ROOT / (r.get("weights") or r["path"])


def prepare():
    space()
    verify_sources()
    HOME.mkdir(parents=True, exist_ok=True)
    BULK.mkdir(parents=True, exist_ok=True)
    seen, records, roster, packets, lists, fields = {}, {}, {}, {}, [], {}
    excluded = Counter()
    sources = {}

    def source(p):
        b = p.read_bytes()
        sources[str(p.relative_to(ROOT))] = digest(b)
        return json.loads(b)

    # A fixed-distance entry may also occur in the older unrestricted roster.
    # Resolve the native policy clock before assigning an identity in either list.
    supplement = source(ROOT / "rl-presentation-local/supplement/registration.json")["roster"][
        "entries"
    ]
    clocks = {}
    for a in supplement:
        if a["clock"] == 256 or (a["event"] == "cat-hurdles" and a["clock"] == 400):
            key = a["event"], a["record"]["checksum"]
            check(clocks.setdefault(key, a["clock"]) == a["clock"], "Conflicting native clock")

    def add(r, version, m, event):
        if not event or event not in ("cat-hurdles", "cat-running", "biped-hurdles", "biped-running"):
            return
        if (event, r["checksum"]) in clocks:
            r = dict(r, legacy_clock=clocks[event, r["checksum"]])
        file = policy_path(r)
        if file not in seen:
            seen[file] = digest(file.read_bytes()) if file.is_file() else None
        if seen[file] != r["checksum"]:
            excluded["missing or changed weights"] += 1
            return
        identity = [version, event] + [
            r.get(f)
            for f in ("checksum", "schema", "view", "recipe", "activation", "legacy_clock", "residual")
        ]
        if r.get("mode") in ("shared", "partner"):
            identity += [r["mode"], r.get("partner")]
        if r.get("residual"):
            identity.append(r["parent"]["checksum"])
        uid = digest(dump(identity))
        if uid not in records:
            records[uid] = r
            label = m.get("name", r["name"])
            if r.get("legacy_clock") in (256, 1600):
                label += " · 12.8 s"
            roster[uid] = dict(
                id=uid,
                name=label,
                version=version,
                event=event,
                body=r["body"],
                group=m.get("group", r["group"]),
                age=m.get("age", r.get("age")),
                seed=m.get("seed", r.get("seed")),
                parent=m.get("parent") or (r.get("parent") or {}).get("name"),
                sha=r["checksum"],
                method=m.get("method") or r.get("method", r["group"]),
                width=m.get("width"),
                schema=r["schema"],
                clock=r.get("legacy_clock"),
                archive=classify(r),
                aliases=[],
                shows=[],
            )
        a = roster[uid]
        for alias in [m.get("name"), r["name"]]:
            if alias and alias != a["name"] and alias not in a["aliases"]:
                a["aliases"].append(alias)
        return uid

    def export(base, bulk, corrected):
        version = "Corrected" if corrected else "Historical"
        actors = source(base / "actors.json")
        for r, m in actors.values():
            add(r, version, m, m.get("event") or r["body"] + "-" + r.get("sport", "hurdles"))
        dbpath = base / "board.sqlite"

        def stable():
            for suf in ("-wal", "-journal"):
                p = Path(str(dbpath) + suf)
                check(not p.exists() or not p.stat().st_size, "Wait for a clean replay snapshot")
            return digest(dbpath.read_bytes())

        before = stable()
        with closing(sqlite3.connect(dbpath.as_uri() + "?immutable=1&mode=ro", uri=True)) as db:
            rows = {
                k: json.loads(b)
                for k, b in db.execute("select id,summary from jobs where status='ready'")
            }
            docs = [json.loads(row[0]) for row in db.execute("select data from lists order by id")]
        check(stable() == before, "Replay index changed")
        sources[str(dbpath.relative_to(ROOT))] = before
        for doc in docs:
            key = doc["key"]
            if key.startswith(("custom-", "mem", "careercloud")) or key in fields:
                continue
            if not corrected and doc["mode"] == "crit":
                continue
            members = []
            for i, j in doc.pop("rows"):
                r, m = actors[i]
                if classify(r):
                    continue
                if j not in rows:
                    members = []
                    break
                s = rows[j]
                check(
                    s["identity"] == ("archive-" if doc.get("archive") else "") + m["identity"],
                    "Replay actor mismatch " + key,
                )
                if corrected:
                    check(s["revision"] == semantics, "Replay revision mismatch")
                if j not in packets:
                    if len(packets) % 256 == 0:
                        space()
                    path = bulk / j[:2] / (j + ".json.gz")
                    blob = path.read_bytes()
                    check(digest(blob) == s["sha"], "Replay checksum " + j)
                    raw = json.loads(gzip.decompress(blob))
                    check(
                        all(raw[k] == s[k] for k in ("course", "start", "physics", "finish", "frames")),
                        "Replay summary",
                    )
                    out = BULK / (s["sha"] + ".gz")
                    if not out.exists():
                        tmp = out.with_suffix(".part")
                        tmp.write_bytes(blob)
                        tmp.replace(out)
                    check(digest(out.read_bytes()) == s["sha"], "Snapshot integrity")
                    packets[j] = s["sha"]
                check(packets[j] == s["sha"], "Ambiguous recording")
                event = s["course"]["body"] + "-" + s["course"]["sport"]
                uid = add(r, version, m, event)
                if uid and key not in roster[uid]["shows"]:
                    roster[uid]["shows"].append(key)
                keys = (
                    "course",
                    "finish",
                    "failure",
                    "elapsed",
                    "time",
                    "prefix",
                    "metres",
                    "archive",
                    "start",
                    "physics",
                    "error_um",
                )
                members.append(
                    dict(m, job=j, status="ready", live=uid, **{k: s[k] for k in keys if k in s})
                )
            if members:
                if not corrected:
                    doc["title"] = "Historical · " + doc["title"]
                doc["version"] = version
                lists.append(dict(doc, size=len(members), ready=len(members), failed=0))
                fields[key] = dict(doc, members=members)

    semantics = source(ROOT / "rl-correction-local/r41/active.json")["semantics"]
    export(CORRECTION / "arena", CORRECTION / "arena/bundles", True)
    export(ARCHIVE, SHARED / "Project_in_RL/rl-population/replays-v1", False)
    for p in sorted((CORRECTION / "common/records").glob("*.json")):
        r = read(p)
        add(r, "Corrected", {}, r["body"] + "-" + r.get("sport", "hurdles"))
    register = source(
        ROOT / "rl-fixed-distance/extras/results/artifacts/fixed-distance-v2/registration.json"
    )
    for r in register["roster"].values():
        # As in fixed_race.study.workload, an explicit sport restricts the entry.
        for sport in ("running", "hurdles"):
            if r.get("sport", sport) == sport:
                add(r, "Historical", {}, r["body"] + "-" + sport)
    for a in supplement:
        r = a["record"]
        add(
            r,
            a["source_version"].capitalize(),
            dict(name=a["name"], seed=a.get("seed"), method=a.get("arm", a["cohort"])),
            a["event"],
        )
    # Restore the original specialist names, including split controllers. Do
    # not infer compatibility for swimmers or repurpose a recorded course.
    from arena_runtime.registry import SPLIT, Registry

    by_sha = {}
    for m in roster.values():
        by_sha.setdefault(m["sha"], []).append(m)
    for name, entry in Registry().entries.items():
        if entry.body == "pool" or entry.mode == "academy":
            continue
        if entry.digest in by_sha:
            for a in by_sha[entry.digest]:
                if name != a["name"] and name not in a["aliases"]:
                    a["aliases"].append(name)
            continue
        body = "cat" if entry.body == "cat" else "biped"
        sport = "hurdles" if entry.cfg["task"] == "cat" and not entry.cfg.get("parent") else "running"
        raw = entry.mode in ("raw", "shared", "partner")
        r = dict(
            name=name,
            body=body,
            group="classic",
            recipe=entry.cfg,
            mode=entry.mode,
            view="",
            schema="raw-biped" if raw else "legacy",
            checksum=entry.digest,
            path=str(entry.path),
        )
        if entry.mode == "partner":
            r["partner"] = digest(SPLIT.read_bytes())
        if name.startswith(("Survival ", "Base ")):
            r["legacy_clock"] = 1600
        add(r, "Historical", dict(method=entry.sense), body + "-" + sport)
    check(
        {"walkernominal", "gap13.0", "width1ordinary", "width2hard"}.issubset(fields),
        "Missing core fields",
    )
    evidence = source(CORRECTION / "arena/metrics.json")
    check(
        evidence["corrected"] and all(stage in evidence["selection"] for stage in ("I", "II", "III")),
        "Study seals",
    )
    for member in fields["width2hard"]["members"]:
        a = roster[member["live"]]
        i = member["id"]
        a["nominee"] = i in evidence["selection"]["III"]["deployment"]
        a["confirmed"] = {
            str(24 * n): evidence["III" + str(n)][i] for n in (1, 2) if i in evidence["III" + str(n)]
        }
    for file in ARCHIVE.glob("art?-?.jpg"):
        shutil.copyfile(file, HOME / file.name)
    data = dict(
        roster=roster,
        records=records,
        packets=packets,
        lists=lists,
        fields=fields,
        evidence=evidence,
        sources=sources,
        semantics=semantics,
        excluded=excluded,
    )
    raw = dump(data)
    filename = digest(raw) + ".json"
    temp = HOME / (filename + ".part")
    temp.write_bytes(raw)
    temp.replace(HOME / filename)
    check(digest((HOME / filename).read_bytes()) == filename[:-5], "Snapshot checksum")
    stage = HOME / "pointer.tmp"
    stage.write_text(filename)
    stage.replace(HOME / "current")
    print(len(roster), "entries", len(fields), "playlists", len(packets), "tapes", excluded, filename)


def snapshot():
    name = (HOME / "current").read_text().strip()
    check(len(name) == 69 and Path(name).name == name, "Invalid snapshot name")
    raw = (HOME / name).read_bytes()
    check(name == digest(raw) + ".json", "Snapshot checksum")
    return json.loads(raw)


def bundle(data, keys):
    check(isinstance(keys, list) and 1 <= len(keys) <= 64, "Invalid batch")
    blocks = []
    for key in keys:
        sha = data["packets"][key]
        b = (BULK / (sha + ".gz")).read_bytes()
        check(digest(b) == sha, "Changed replay")
        blocks.append(gzip.decompress(b))
    return b"[" + b",".join(blocks) + b"]"
