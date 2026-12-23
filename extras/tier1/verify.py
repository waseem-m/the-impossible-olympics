"""Independent count and denominator checks on the public score tables."""
from pathlib import Path
import hashlib
import math
import json

import numpy as np

from tier1.readout import COHORTS, unpack, E, P


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11), (a, b)


def verify(folder, results):
    """Recount from individual starts and compare independent estimates."""
    reference = {}
    frozen_tests = 0
    for name, table in results.items():
        if name == "holm":
            assert set(table.values()).issubset({1.}) and len(table) == 8
            continue
        raw = unpack(folder, name)
        run = raw["study"] == "running"
        m = "metres" if run else "legal"
        field = "event" if run else "panel"
        keys = E if run else P
        arm = {}
        for blob in raw["records"]:
            body = raw["body"]
            assert len(blob["digest"]) == 64
            checked = {}
            commands = 0
            for row in blob["rows"]:
                k = row["key"]
                assert reference.setdefault((body, k), row["start"]) == row["start"]
                commands += row["commands"]
                assert len(row["trace"]) == 64
                if run:
                    assert row["time"] == row["commands"]/(20 if body == "cat" else 125)
                    assert sum(row["applied"]) == row["commands"] <= sum(row["plan"])
                    if not row["survive"]:
                        assert body == "biped"
                    close(row["recovery"], row["at_b2"]-row["at_b"])
                    close(row["response"], row["at_a2"]-row["at_a"])
                    if blob["kind"] == "attacked":
                        continue
                else:
                    assert row["legal"] == int(row["time"] is not None)
                    if row["legal"]:
                        assert row["prefix"] == (7 if body == "cat" else 3)
                        assert not (row["fall"] or row["hit"])
                    if row["panel"] == "attacked":
                        continue
                assert (k, row[field]) not in checked
                checked[k, row[field]] = row[m]
            assert commands == blob["commands"]
            if not checked:
                continue
            assert len(checked) == 96*len(keys)
            a, s = blob["arm"], str(blob["seed"])
            arm.setdefault(a, {})[s] = checked
            for g in keys:
                values = [q for (_, p), q in checked.items() if p == g]
                assert len(values) == 96
                close(sum(values)/96, table["levels"][a][g][s][m])
        needed = E[4:] if run else P[:1]
        for test, label in table["primary"].items():
            if not label:
                continue
            first, second = label.split("/")[0].split("-")
            blocks = raw["eligible"] if test == "R3" else raw["blocks"]
            counts = []
            for seed in blocks:
                left, right = [arm[a][str(seed)] for a in (first, second)]
                counts.append(math.fsum(v-right[k, e] for (k, e), v in left.items()
                                        if e in needed)/(96*len(needed)))
            values = table["effects"][label]
            for value, saved in zip(counts, values["seeds"], strict=True):
                close(value, saved)
            close(sum(counts)/len(counts), values["effect"])
            frozen_tests += 1
        if not table["rival"]:
            continue
        # Expected reassignment via direct averaging over all 96 donor indices.
        # This is deliberately independent of the resampling implementation.
        for j, s in enumerate(table["rival"]["blocks"]):
            if run:
                rec = raw["opponent"][str(s)]
                x = np.array(rec["scores"])[..., 0]
                c = np.array(rec["state"])
            else:
                x = np.array(raw["opponent"]["scores"])[:, None, :]
                c = np.array(raw["opponent"]["actions"][str(s)]["learned"])[:, None]
            direct = np.mean([x[i, l, c[i, l]] for l in range(x.shape[1]) for i in range(96)])
            permuted = np.mean([x[:, l, c[:, l]] for l in range(x.shape[1])])
            close(direct, table["rival"]["learned"][j])
            close(permuted, table["rival"]["reassigned"][j])
    if set(COHORTS).issubset(results):
        assert "holm" in results
    receipt = Path(folder)/"digest.json"
    if receipt.exists():
        hashes = json.loads(receipt.read_text())
        for name in results:
            if name != "holm":
                buf = (Path(folder)/(name+".json.gz")).read_bytes()
                assert hashlib.sha256(buf).hexdigest() == hashes[name]
    print("Checked", frozen_tests, "eligible motor tests and", len(reference), "body/key states.")
