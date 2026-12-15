"""Only graduate races from the requested student enter the native geometry check."""

import unittest
from academy.umpire import finalists


class Sources(unittest.TestCase):
    def test_one_student_per_file(self):
        records = [
            dict(unit="128", skill="race", arm="ramp"),
            dict(unit="64", skill="race", arm="ramp"),
            dict(unit="128", skill="long", arm="ramp"),
        ]
        self.assertEqual(list(finalists(records, 3301, per_seed=True)), [dict(records[0], seed=3301)])
        self.assertNotIn("seed", records[0])
        with self.assertRaises(ValueError):
            list(finalists([dict(records[0], seed="3302")], 3301, per_seed=True))
        with self.assertRaises(KeyError):
            list(finalists([dict(skill="race")], 3301, per_seed=True))

    def test_combined_pilot_needs_explicit_seed(self):
        records = [dict(skill="race", seed=str(s)) for s in [3201, 3202]]
        self.assertEqual(
            list(finalists(records, 3202, per_seed=False)), [dict(skill="race", seed=3202)]
        )
        with self.assertRaises(KeyError):
            list(finalists([dict(skill="race")], 3201, per_seed=False))
