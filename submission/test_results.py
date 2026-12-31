"""Small counterexamples for the public reproduction checks."""
import unittest

from check_results import ARMS, confirmation, match_races, seed_scores


def record(arm, start="same"):
    return dict(kind="final", arm=arm, split="ordinary", seed=101, rows=[
        dict(key=10, event="to_ice", start=start, plan=[1, 2], metres=3.0)
    ])


class MatchingTests(unittest.TestCase):
    def test_same_starts_in_any_arm_order(self):
        races = match_races([record(arm) for arm in reversed(ARMS)])
        self.assertEqual(set(races[101, "to_ice", 10]), set(ARMS))

    def test_unpaired_lane_is_rejected(self):
        records = [record(arm) for arm in ARMS]
        for bad in (records[:-1], records + [records[0]], [record("T1", "other"), *records[1:]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                match_races(bad)

    def test_seed_is_the_unit_of_replication(self):
        row = dict(method="PPO", seed="1", score="3", fixed="2", changed="4")
        for bad in ([row], [row, row], [dict(row, score="3.2")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                seed_scores(bad, "method", ["PPO"], {1, 2})

    def test_panel_integrity(self):
        row = dict(id="Living", tier="ordinary", metres="24", n="288", finishes="144", rate=".5")
        for bad, message in (([row], "Incomplete"), ([row, row], "Duplicate"),
                             ([dict(row, n="144")], "Wrong panel"),
                             ([dict(row, rate="1")], "Inconsistent rate")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                confirmation(bad)
