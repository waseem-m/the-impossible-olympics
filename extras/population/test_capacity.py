import unittest

from .backfill import split


class CapacityTests(unittest.TestCase):
    def test_priority_and_yield(self):
        for upstream in range(22):
            for visual in range(9):
                for generic in range(22 - visual):
                    for queued in (0, 2, 8):
                        permitted, budget = split(21, upstream, queued, visual, generic)
                        self.assertLessEqual(permitted, queued)
                        self.assertLessEqual(permitted + generic, max(21 - upstream, generic))
                        self.assertLessEqual(budget + max(visual, permitted), max(21 - upstream, visual))
                        if not queued and not visual:
                            self.assertEqual(budget, 21 - upstream)
        self.assertEqual(split(21, 6, 8, 0, 0), (8, 7))
        self.assertEqual(split(21, 21, 8, 5, 10), (0, 0))
        self.assertEqual(split(21, 6, 8, 0, 15), (0, 7))
