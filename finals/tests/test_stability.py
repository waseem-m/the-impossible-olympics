import unittest
from walk import effective_rate, first
from stability import repeats

class TestRates(unittest.TestCase):
    def test_constancy(self):
        for _,c in first():
            assert {effective_rate(c,r) for r in (1,128,512,1536)}=={c["lr"]}
    def test_taper(self):
        for _,c in repeats():
            assert effective_rate(c,0)==effective_rate(c,1536)==.0001
            assert effective_rate(c,3072)==.00001
            self.assertAlmostEqual(effective_rate(c,2304),.000055)
            assert all(effective_rate(c,r)>=effective_rate(c,r+1) for r in range(3072))
