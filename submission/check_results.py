"""Reconstruct the V4.1 evidence from a clone with Python's standard library."""

import distillation
import final_evidence
import hurdles
import learning_results
import physics
from evidence_io import EVIDENCE, read_rows, verify_files, verify_sources

# Keep the original submission API, including imports used by train_agent.py.
from final_evidence import NOMINEE, confirmation
from final_evidence import RESULTS as CORRECTED
from learning_results import TABLES, seed_scores
from physics import ARMS, match_races

__all__ = [
    "ARMS",
    "CORRECTED",
    "NOMINEE",
    "TABLES",
    "confirmation",
    "match_races",
    "read_rows",
    "seed_scores",
]


def main():
    print(f"V4.1 | {verify_files()} evidence files verified (SHA-256)")
    verify_sources()
    learning_results.algorithms()
    learning_results.atlas(read_rows(EVIDENCE / "controls/atlas.csv"))
    learning_results.rewards()
    physics.check()
    hurdles.check(include_spacing=False)
    distillation.check()
    print("Act V | complementary policies and independent confirmation")
    hurdles.spacing(read_rows(EVIDENCE / "spacing/matched.csv"))
    final_evidence.check()
    print("PASS | Tables 2–11 point estimates and Figures 1–7 data, including Atlas rescoring.")
    print("Use ./submission/run verify for Table 1 input sizes and Table 11 intervals.")
    print("This checks saved evidence. Film rendering, full training and ancillary sweeps are separate.")


if __name__ == "__main__":
    main()
