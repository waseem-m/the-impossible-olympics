"""Reject invalid joins and silent missing classroom data."""
import unittest

from rival.figures import one, series


class FigureTest(unittest.TestCase):
    def setUp(self):
        self.sample = [dict(i="2",runner="Switch",v="-3.5"),dict(i="1",runner="Relay",v="1.2")]

    def test_reordered_data(self):
        result = series(self.sample,"i",[1,2],"v")
        self.assertEqual(result.tolist(),[1.2,-3.5])
        self.assertEqual(one(self.sample,runner="Switch")["v"],"-3.5")

    def test_bad_data(self):
        for bad in (self.sample[:1],self.sample*2,[self.sample[0],dict(self.sample[1],v="nan")],
                    [self.sample[0],dict(self.sample[1],i="3")]):
            with self.assertRaises(AssertionError):
                series(bad,"i",[1,2],"v")
        with self.assertRaises(ValueError):
            one(self.sample,runner="New")
        with self.assertRaises(ValueError):
            one(self.sample*2,runner="Relay")
