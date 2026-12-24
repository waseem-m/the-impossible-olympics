"""Regression tests for the overnight race pairing and finalist selection rules."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from overnight.finalists import best, manifest
from overnight.review_evidence import distance_summary, earth_pairs, landing_phase
from tier1.common import save, sha, write_csv


def race(key, finished, metres, **changes):
    return dict(dict(key=key, event="earth", time=20. if finished else 5., survive=finished,
                     metres=metres, start=f"start-{key}", physics="earth", plan=[2500, 0, 0, 0]),
                **changes)


class PairingTests(unittest.TestCase):
    def test_reliability_gain_can_coexist_with_slower_joint_finishers(self):
        challenger = [race(1, 1, 90.), race(2, 1, 90.), race(3, 0, 35.), race(4, 0, 20.)]
        frozen = [race(4, 0, 10.), race(2, 0, 10.), race(1, 1, 100.), race(3, 1, 95.)]
        pairs = earth_pairs(challenger, frozen, range(1, 5))
        result = distance_summary(pairs)
        self.assertEqual(result["joint_delta_m"], -10.)
        self.assertEqual(result["all_delta_m"], 5.)
        labels = ("joint", "candidate_only", "reference_only", "neither")
        self.assertTrue(all(result[label+"_n"] == 1 for label in labels))
        self.assertEqual(sum(result[label+"_contribution_m"] for label in labels), 5.)

    def test_reject_duplicate_missing_or_mismatched_races(self):
        panel = [race(1, 1, 90.), race(2, 1, 89.)]
        for cases in ([panel[0], panel[0]], [panel[0]],
                      [race(1, 1, 90., start="wrong"), panel[1]],
                      [race(1, 1, 90., physics="wrong"), panel[1]],
                      [race(1, 1, 90., plan=[2499, 1, 0, 0]), panel[1]]):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                earth_pairs(panel, cases, (1, 2))

    def test_empty_joint_subset_has_no_pace_estimate(self):
        result = distance_summary(earth_pairs([race(1, 0, 20.)], [race(1, 1, 90.)], (1,)))
        self.assertEqual(result["joint_n"], 0)
        self.assertIsNone(result["joint_delta_m"])


class SelectionTests(unittest.TestCase):
    def test_finish_floor_pace_and_tie_break(self):
        def entry(name, age, finishes, distance):
            return dict(name=name, age=str(age), finishes=str(finishes), n="10", distance=str(distance))
        unreliable = entry("a", 100, 8, 110)
        stable = entry("c", 100, 10, 90)
        fast_old = entry("b", 100, 9, 100)
        fast_new = entry("b", 200, 9, 100)
        self.assertEqual(best([fast_new, unreliable, stable, fast_old], "distance"), fast_old)
        self.assertEqual(best([unreliable, entry("d", 100, 7, 120)], "distance"), unreliable)

    def test_finalist_uses_only_development_at_positive_common_ages(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            leaf = base/"overnight-eval-a-v2"
            leaf.mkdir()
            save(leaf/"complete.json", {})
            save(leaf/"registration.json", {"common": [0, 100]})
            entries = [("eligible", 100, "development", 90), ("wrong-age", 200, "development", 120),
                       ("age-zero", 0, "development", 130), ("test-winner", 100, "independent", 140)]
            summary, development = [], []
            for name, age, split, distance in entries:
                checkpoint = leaf/f"{name}.pt"
                checkpoint.write_text(name)
                digest = sha(checkpoint)
                summary.append(dict(name=name, age=age, split=split, finishes=10, n=10,
                                    distance=distance, checkpoint=digest))
                if split == "development":
                    development.append(dict(item=dict(name=name, age=age, sha256=digest, path=str(checkpoint))))
            write_csv(leaf/"summary.csv", summary)
            save(leaf/"development.json", development)
            with patch("overnight.finalists.records", return_value={}):
                chosen, = manifest(base)
            self.assertEqual((chosen["name"], chosen["age"], chosen["category"]), ("eligible", 100, "earth"))


class LandingPhaseTests(unittest.TestCase):
    def test_stages_use_touchdown_after_the_crossing_flight(self):
        # An earlier floor contact does not count. A low flight tick without
        # foot contact also does not count as touchdown.
        gap = np.array([0., .02, .03, .01, 0.])
        feet = np.array([[True, False], [False, False], [False, False], [False, False], [True, False]])
        self.assertEqual(landing_phase(2, gap[:4], feet[:4]), "pre_touchdown")
        self.assertEqual(landing_phase(2, gap, feet), "post_touchdown_under_200ms")
        self.assertEqual(landing_phase(2, np.concatenate((gap, np.zeros(100))),
                                       np.vstack((feet, np.tile(feet[-1], (100, 1))))),
                         "post_touchdown_200ms_elapsed")
        self.assertEqual(landing_phase(0, gap, feet), "unclassified_flight")


if __name__ == "__main__":
    unittest.main()
