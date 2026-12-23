"""Read-only audit of the archives behind the reassessment (stdlib only)."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def audit(workspace, repo):
    ledger = repo / "extras/results/ledger/cost.csv"
    history = {}
    for sport in ("cat", "walk", "physics", "pool"):
        fits = [r for r in rows(ledger) if r["task"] == sport]
        fields = ("width", "learning_rate", "discount", "gae_lambda", "clip", "epochs", "batch")
        grid = {k: sorted({float(r[k]) for r in fits}) for k in fields}
        history[sport] = dict(fits=len(fits), decisions=sum(int(r["decisions"]) for r in fits),
            seed_labels=len({r["seed"] for r in fits}),
            settings={k: [v[0], v[-1], len(v)] for k, v in grid.items()})

    audited = workspace / "artifacts/athlete-audit-v1/registration.json"
    wanted = {"Leap", "length/usual0/4096", "memory.progressive.4114@384",
              "horizon/wide/1536", "Switch", "Spring", "Flux"}
    identities = {}
    for r in read(audited)["records"]:
        for n in {x["name"] for x in [r, *r["aliases"]]} & wanted:
            p = workspace / r["path"]
            assert digest(p) == r["checksum"], n
            identities[n] = dict(sha256=r["checksum"], source=r["source"],
                                 schema=r["schema"], lifetime=r["lifetime"])
    assert set(identities) == wanted

    stage32 = workspace / "athlete-budget-extensions/extras/results/artifacts"
    core = workspace / "athlete-refinement/extras/results/artifacts"
    compact = repo / "docs/plans/refinement-evidence"
    comparison = core / "pr33-fixed-endpoint-review/raw.json"
    comparison_ref = read(compact / "fixed-endpoint-review.json")
    assert digest(comparison) == comparison_ref["raw_sha256"]
    source = read(comparison)
    match_counts = Counter()
    for j in source["pairs"]:
        study = j["study"]
        before, after = j["before"], j["after"]
        n = before["name"]
        if study == "B":
            old = stage32 / f"full-biped-gae-v1/fits/{n}/{before['age']}.pt"
            new = core / f"three-hour-hurdles/{n}/{after['age']}.pt"
        else:
            old = stage32 / f"earth-extension-{study.lower()}-v1/{n}/age-{before['age']:03}/policy.pt"
            new = core / f"three-hour-earth-{study.lower()}/{n}/age-{after['age']:03}/policy.pt"
        assert digest(old) == before["sha256"]
        assert digest(new) == after["sha256"]
        field = "legal" if study == "B" else "survive"
        arm = n.split("-", 1)[1] if study == "B" else n.split("-")[1] if study == "A" else "native"
        for a, b in zip(j["prior_rows"], j["extended_rows"], strict=True):
            keys = ("key", "panel", "event", "start", "physics", "tape")
            assert tuple(a.get(k) for k in keys) == tuple(b.get(k) for k in keys)
            for k, x in [("n", 1), ("old", a[field]), ("new", b[field]),
                         ("gained", not a[field] and b[field]), ("lost", a[field] and not b[field])]:
                match_counts[study, arm, k] += x

    initial = workspace / "tier1-initial-tranche/extras/results/artifacts/tier1-improvement-initial-v1/motor"
    missing_long_cells = {}
    for cell in (2, 3):
        for seed in (190451, 190452):
            n = f"A-cell{cell}-{seed}"
            run = initial / n
            origin = read(run / "origin.json")
            assert origin["seed"] == seed and origin["lambda"] == .995
            receipts = {}
            for age in (225, 300):
                slot = run / f"age-{age:03}"
                r = read(slot / "complete.json")
                assert r["age"] == age
                assert digest(slot / "resume.pt") == r["resume"]
                assert digest(slot / "policy.pt") == r["policy"]
                receipts[str(age * 3000)] = r["resume"]
            missing_long_cells[n] = dict(gamma=origin["gamma"], gae_lambda=origin["lambda"],
                                         recovery_sha256=receipts, parity="not replayed in this audit")

    # Quantify development-peak selection optimism without proposing new candidates.
    validation_gap = {}
    for kind in ("a", "b", "leap"):
        path = core / f"three-hour-eval-{kind}"
        receipts = read(compact / "receipts.json")[f"three-hour-eval-{kind}"]
        assert all(digest(path / name) == sha for name, sha in receipts.items())
        chosen = read(path / "selection.json")
        data = rows(path / "summary.csv")
        gaps = []
        for name, choice in chosen.items():
            rate = {r["split"]: int(r["finishes"]) / int(r["n"]) for r in data
                    if r["name"] == name and int(r["age"]) == choice["selected_age"]}
            assert set(rate) == {"validation", "independent"}
            gaps.append(100 * (rate["independent"] - rate["validation"]))
        validation_gap[kind] = dict(careers=len(gaps), mean_independent_minus_validation_pp=fmean(gaps))

    return dict(ledger_sha256=digest(ledger), historical_ranges=history,
                athlete_registry_sha256=digest(audited), inspected_checkpoints=identities,
                pr33_paired_raw_sha256=digest(comparison),
                verified_endpoint_checkpoint_pairs=len(source["pairs"]),
                endpoint_totals={f"{s}/{arm}":{k:match_counts[s,arm,k] for k in ("n","old","new","gained","lost")}
                                 for s,arm in sorted({(s,arm) for s,arm,k in match_counts})},
                selected_validation_gap=validation_gap, higher_lambda_archives=missing_long_cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    a = p.parse_args()
    print(json.dumps(audit(a.workspace, a.repo), indent=2, sort_keys=True))
