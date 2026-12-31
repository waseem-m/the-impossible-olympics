"""Build a local, catalog-bound score index from completed, verified evidence only."""

import csv
import json
import math
from collections import Counter, defaultdict
from statistics import fmean

from .catalog import CORRECTION, HOME, ROOT, check, digest, dump, read, snapshot

PRESENT = ROOT / "rl-presentation-local"
LINES = {"biped-hurdles": 24, "biped-running": 50, "cat-hurdles": 80, "cat-running": 110}
CLOCKS = {"biped-hurdles": 1500, "biped-running": 2500, "cat-hurdles": 600, "cat-running": 400}
TIERS = ("nominal", "ordinary", "hard")
VERSION = "scientific-correction-v2"


def stamp(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def verified(path, expected):
    raw = path.read_bytes()
    check(digest(raw) == expected, "Score source changed: " + path.name)
    return raw


def public_entry(a, record):
    # Component B reused an original controller under corrected evaluation.
    # The directory it appears in does not identify its training protocol.
    if record.get("comparison") == "B":
        return dict(a, version="Historical", width=a.get("width") or record.get("critic"))
    if a["version"] == "Scientific-correction-v2":
        return dict(a, version="Corrected")
    return a


def deployment(event, r, clock=None):
    # Same weights can be deployed through different clocks, sensors or action adapters.
    model = [
        r["checksum"],
        r["schema"],
        r.get("view"),
        r.get("activation", "native"),
        r.get("recipe"),
        bool(r.get("weights")),
        bool(r.get("residual")),
    ]
    if r.get("group") == "post-tier1-earth":
        model.append("direct-earth-correction")
    if r.get("residual"):
        model.append(r["parent"]["checksum"])
    if r.get("mode") in ("partner", "shared"):
        model.extend((r["mode"], r.get("partner")))
    return stamp([event, clock or r.get("legacy_clock") or CLOCKS[event], model])


def cell(won, n, speed, progress):
    check(type(n) is int and type(won) is int and 0 <= won <= n and n > 0, "Invalid legal finish count")
    check(
        math.isfinite(progress)
        and progress <= 1
        and (
            (speed is None and won == 0)
            or (won and speed is not None and math.isfinite(speed) and speed > 0)
        ),
        f"Invalid performance {won}/{n} {speed=} {progress=}",
    )
    return dict(won=won, n=n, speed=speed, progress=progress)


def counts(tiers):
    return {t: row["n"] for t, row in tiers.items()}


class Index:
    def __init__(self, data, proof):
        self.proof = proof
        self.links = {i: deployment(a["event"], data["records"][i]) for i, a in data["roster"].items()}
        self.available = set(self.links.values())
        self.tables = defaultdict(dict)

    def task(self, name):
        path = CORRECTION.parent / "receipts" / (digest(name.encode()) + ".json")
        return json.loads(verified(path, self.proof["tasks"][name]))["result"]

    def put(self, key, panel, distance, tiers, expected, reference=False):
        check(counts(tiers) == expected, "Incomplete performance panel " + panel)
        if key not in self.available:
            return
        if reference:
            tiers = {t: dict(q, reference=True) for t, q in tiers.items()}
        rows = self.tables[key].setdefault(panel, {})
        check(rows.setdefault(distance, tiers) == tiers, "Conflicting scores for the same deployment")

    def fixed(self):
        base = CORRECTION / "native/events/v2"
        for phase in ("dev", "validation", "independent"):
            token = self.task("events/v2/" + phase)["verified"]
            evidence = json.loads(verified(base / (phase + "-verified.json"), token))
            design = json.loads(verified(base / (phase + ".json"), evidence["seal"]))
            roster = json.loads(verified(base / "roster.json", design["roster"]))
            check(
                roster["semantics"] == self.proof["semantics"] and roster["version"] == "v2",
                "Version mismatch",
            )
            expected = Counter(q["tier"] for q in design["panel"])
            for race, groups in design["choices"].items():
                for event, ids in groups.items():
                    table = evidence["panels"][event + "-" + race]
                    field = roster["fields"][event]
                    distance = LINES[event] * (2 if race == "extended" else 1)
                    check(
                        distance == field[race]["line"] and set(table) == set(ids),
                        "Fixed-distance roster",
                    )
                    for i, tiers in table.items():
                        # Fixed-distance 'pace' is absolute finisher speed. Population
                        # 'pace' is a separate, paired relative change and is never used.
                        scores = {
                            t: cell(q["finishes"], q["n"], q["pace"], q["progress"])
                            for t, q in tiers.items()
                        }
                        self.put(
                            deployment(event, field["records"][i]),
                            "fixed-" + phase,
                            distance,
                            scores,
                            expected,
                            reference=i in design["comparators"][race][event],
                        )

    def confirmations(self):
        for study in ("Final", "I", "II", "III"):
            name = study + "-confirmation.csv"
            table = verified(CORRECTION / "reports" / name, self.proof["outputs"][name])
            lock = f"studies/{study}/confirmation-lock.json"
            seal = json.loads(verified(CORRECTION / lock, self.proof["proof"][lock]))
            grouped = defaultdict(dict)
            for q in csv.DictReader(table.decode().splitlines()):
                i = q["id"]
                check(
                    seal["records"][i]["checksum"] == q["actor"]
                    and (i in seal["allowed"]) == (q["allowed"] == "True"),
                    "Confirmation identity",
                )
                group = grouped[i, int(q["metres"])]
                check(q["tier"] not in group, "Duplicate tier")
                group[q["tier"]] = cell(
                    int(q["finishes"]),
                    int(q["n"]),
                    float(q["speed"]) if q["speed"] else None,
                    float(q["progress"]),
                )
            check(
                set(grouped) == {(i, n) for i in seal["records"] for n in (24, 48)},
                "Confirmation roster",
            )
            for (i, distance), tiers in grouped.items():
                self.put(
                    deployment("biped-hurdles", seal["records"][i]),
                    study,
                    distance,
                    tiers,
                    dict(nominal=96, ordinary=288, hard=144),
                    reference=i not in seal["allowed"],
                )

    def training_panels(self):
        # Published per-job checksums cover both distances, including the archive
        # screen and intermediate checkpoints outside the critic replay shortlist.
        fingerprints = {}
        for job in self.proof["tasks"]:
            kind, _, i = job.partition("/")
            if kind not in ("measure", "screen", "validate"):
                continue
            rec = read(CORRECTION / f"common/records/{i}.json")
            key = deployment("biped-hurdles", rec)
            if key not in self.available:
                continue
            proof = self.task(job)
            for phase in (
                ("dev", "validation")
                if kind == "measure"
                else ("dev",)
                if kind == "screen"
                else ("validation",)
            ):
                expected = dict(zip(TIERS, (12, 36, 24) if phase == "dev" else (32, 96, 48)))
                for n, sha in zip((1, 2), proof[phase], strict=True):
                    path = CORRECTION / f"common/races/{phase}/{n}/{i}.json"
                    packet = json.loads(verified(path, sha))
                    semantics = self.proof["semantics"]
                    identity = stamp(
                        [
                            VERSION,
                            semantics,
                            rec["checksum"],
                            rec["schema"],
                            rec["view"],
                            rec.get("activation", "native"),
                            rec["recipe"],
                            bool(rec.get("residual")),
                            bool(rec.get("weights")),
                        ]
                    )
                    check(
                        packet["id"] == i
                        and packet["checkpoint"] == rec["checksum"]
                        and packet["semantics"] == semantics
                        and packet["adapter"] == VERSION
                        and packet["identity"] == identity,
                        "Checkpoint or input adapter mismatch",
                    )
                    rows = packet["rows"]
                    fingerprint = (
                        packet["panel"],
                        [(r["key"], r["tier"], r["start"], r["physics"], r["layout"]) for r in rows],
                    )
                    check(
                        fingerprints.setdefault((phase, n), fingerprint) == fingerprint
                        and all(r["distance"] == 24 * n for r in rows)
                        and Counter(r["tier"] for r in rows) == expected,
                        "Unmatched hurdle scenarios",
                    )
                    scores = {}
                    for tier in TIERS:
                        trials = [r for r in rows if r["tier"] == tier]
                        speeds = [r["distance"] / r["time"] for r in trials if r["finish"]]
                        progress = fmean(min(1, r["metres"] / r["distance"]) for r in trials)
                        scores[tier] = cell(
                            len(speeds), len(trials), fmean(speeds) if speeds else None, progress
                        )
                    self.put(key, "hurdles-" + phase, 24 * n, scores, expected)

    def supplementary(self, status, doc):
        base = PRESENT / "supplement"
        sha = (base / "registration.sha256").read_text().strip()
        spec = json.loads(verified(base / "registration.json", sha))
        protocol = "rl-correction-local/" + VERSION + "/protocol.json"
        original = json.loads(verified(ROOT / protocol, spec["controls"][protocol]))
        check(
            original["semantics"] == spec["semantics"]
            and spec["protocol"] == "fixed-distance-v2"
            and spec["revision"] == "presentation-v1",
            "Supplementary registration",
        )
        entries = {a["id"]: a for a in spec["roster"]["entries"]}
        blocks = [b for b in doc["blocks"] if b["status"] == "supplementary"]
        check(
            len(blocks) == len(spec["comparisons"]) == status["blocks"]["supplementary"],
            "Incomplete cohorts",
        )
        results = defaultdict(dict)
        for b in blocks:
            check(
                b["sources"] == [sha]
                and b["columns"][4:8] == ["Finished", "95% interval", "Finishers m/s", "Progress"],
                "Unrecognized supplementary table",
            )
            for i, _, distance, tier, finished, _, speed, progress, *_ in b["rows"]:
                if tier == "all":
                    continue
                won, n = map(int, finished.split("/"))
                score = cell(won, n, speed, progress)
                check(results[i, distance].setdefault(tier, score) == score, "Conflicting cohort rows")
        check(
            set(results) == {(i, n * LINES[a["event"]]) for i, a in entries.items() for n in (1, 2)},
            "Missing cohorts",
        )
        expected = Counter(q["tier"] for q in spec["panel"])
        for (i, distance), tiers in results.items():
            a = entries[i]
            check(
                a["interface_verified"]
                and a["sha256"] == a["record"]["checksum"]
                and a["evaluation"] == VERSION,
                "Unverified supplementary entrant",
            )
            self.put(
                deployment(a["event"], a["record"], a["clock"]), "supplement", distance, tiers, expected
            )


def verify_replays(index, data):
    # Reject a stale join even if both source files are individually intact.
    for n in (1, 2):
        for member in data["fields"][f"width{n}hard"]["members"]:
            key = index.links[member["live"]]
            for tag, panel in (
                ("dev", "hurdles-dev"),
                ("validation", "hurdles-validation"),
                ("I", "I"),
                ("II", "II"),
                ("III", "III"),
            ):
                source = data["evidence"][tag + str(n)].get(member["id"])
                if source is None:
                    continue
                for tier in TIERS:
                    row = index.tables[key][panel][24 * n][tier]
                    for k in ("won", "n", "speed", "progress"):
                        a, b = row[k], source[tier][k]
                        check(
                            a == b
                            or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-12)),
                            "Replay and index disagree: " + member["id"],
                        )


def build(data):
    status = read(PRESENT / "status.json")
    doc = read(PRESENT / "summary.json")
    release = status["supplement_release"]
    check(
        doc["supplement_release"] == release
        and stamp(doc["blocks"]) == status["content"]
        and not status["warning"],
        "Presentation snapshot unavailable or changing",
    )
    proof = json.loads(verified(CORRECTION / "reports/verification.json", release["proof"]))
    check(
        proof["semantics"] == data["semantics"] and proof["build"] == release["build"],
        "Wrong scientific version",
    )
    index = Index(data, proof)
    index.fixed()
    index.confirmations()
    index.supplementary(status, doc)
    index.training_panels()
    verify_replays(index, data)
    return dict(
        schema=2,
        release=release,
        summary=status["content"],
        asOf=doc["time"],
        links={i: key for i, key in index.links.items() if key in index.tables},
        tables=index.tables,
    )


def prepare():
    data = snapshot()
    scores = build(data)
    scores["catalog"] = digest(dump(data))
    raw = dump(scores)
    sha = digest(raw)
    temp = HOME / "scores.part"
    temp.write_bytes(raw)
    verified(temp, sha)
    temp.replace(HOME / f"scores-{sha}.json")
    pointer = HOME / "scores.tmp"
    pointer.write_text(sha)
    pointer.replace(HOME / "scores.current")
    print(
        len(scores["links"]),
        "library entries,",
        len(scores["tables"]),
        "deployments,",
        len(raw),
        "bytes",
        sha,
    )


def load(data, research=False):
    try:
        sha = (HOME / "scores.current").read_text().strip()
        check(len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), "Invalid score pointer")
        scores = json.loads(verified(HOME / f"scores-{sha}.json", sha))
        check(scores["schema"] == 2 and scores["catalog"] == digest(dump(data)), "Stale catalog")
        links = {
            i: k for i, k in scores["links"].items() if research or not data["roster"][i]["archive"]
        }
        return dict(
            asOf=scores["asOf"],
            links=links,
            tables={k: scores["tables"][k] for k in set(links.values())},
        )
    except (OSError, KeyError, ValueError, TypeError):
        return None
