"""Guard the published values independently of the evidence file checksums."""

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import learning_results
import physics
from check_results import CORRECTED, NOMINEE, confirmation
from evidence_io import EVIDENCE, read_rows, verify_files


class EvidenceTests(unittest.TestCase):
    def test_revised_count_with_consistent_rate(self):
        rows = list(read_rows(CORRECTED / "Final-confirmation.csv"))
        confirmation(rows)
        row = next(r for r in rows if (r["id"], r["metres"], r["tier"]) == (NOMINEE, "48", "ordinary"))
        row.update(finishes="270", rate=str(270 / 288))
        with self.assertRaisesRegex(ValueError, "Published finishes changed"):
            confirmation(rows)

    def test_digest_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "submission/evidence"
            base.mkdir(parents=True)
            data = base / "data.csv"
            ledger = base / "records.sha256"
            data.write_bytes(b"v1")
            entry = hashlib.sha256(b"v1").hexdigest() + "  submission/evidence/data.csv\n"
            ledger.write_text(entry)
            self.assertEqual(verify_files(root), 1)
            for data_bytes, line in ((b"v2", entry), (b"v1", "a" * 64 + entry[64:]), (None, entry)):
                if data_bytes:
                    data.write_bytes(data_bytes)
                else:
                    data.unlink()
                ledger.write_text(line)
                with self.assertRaisesRegex(ValueError, "missing|changed"):
                    verify_files(root)

    def test_weighting_instead_of_pooling_ten_tracks(self):
        # Four tracks at 2 m and six at 4 m give 3.2 m if accidentally pooled.
        row = {"method": "PPO", "seed": "1", "fixed": "2", "changed": "4", "score": "3.2"}
        with self.assertRaisesRegex(ValueError, "family weights"):
            learning_results.seed_scores([row], "method", ["PPO"], {1})

    def test_coherent_but_changed_learning_summary(self):
        with self.assertRaisesRegex(ValueError, "PPO mean"):
            learning_results.summarize(
                {"PPO": {1: 40.0, 2: 42.0}}, {"PPO": learning_results.ENDPOINTS["PPO"]}
            )

    def test_replay_missing_one_command(self):
        rows = list(read_rows(EVIDENCE / "controls/atlas.csv"))
        with self.assertRaisesRegex(ValueError, "Incomplete Atlas"):
            learning_results.atlas(rows[1:])

    def test_different_joint_speed_same_finish_count(self):
        rows = list(read_rows(physics.CONTROLS / "cat_example.csv"))
        for r in rows:
            if r["T1_s"]:
                r["T6_s"] = str(float(r["T6_s"]) + 1)
        with self.assertRaisesRegex(ValueError, "joint"):
            physics.single_pair(rows)

    def test_remove_a_supplementary_seed(self):
        rows = list(read_rows(physics.CONTROLS / "cat_hard.csv"))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "cohort"):
            physics.supplementary(r for r in rows if r["seed"] != "101")

    def test_swap_two_seed_counts_without_changing_the_total(self):
        rows = list(read_rows(physics.CONTROLS / "cat_hard.csv"))
        selected = [r for r in rows if r["distance_m"] == "220" and r["training"] == "T5"]
        a, b = selected[:2]
        a["finishes"], b["finishes"] = b["finishes"], a["finishes"]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "comparison changed"):
            physics.supplementary(rows)
