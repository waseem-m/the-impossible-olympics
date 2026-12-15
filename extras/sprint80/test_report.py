import unittest
from sprint80.report import versus
from sprint80.analysis import points
from sprint80.race import outcome, ROOT, race
from sprint80.learn import opposition, POOL


class Results(unittest.TestCase):
    def test_shared(self):
        a = [None,None,1800,1800,1800]
        b = [None,2000,1800,None,1700]
        self.assertEqual(versus(a,b,range(5)),[-.2,.2,.4,.2,.2])
        for t in a:
            self.assertEqual(outcome(t,b),sum(points(t,u) for u in b)/5)

    @unittest.skipUnless((ROOT/"pool.csv").exists(),"optional cache")
    def test_regenerate(self):
        pool = opposition(ROOT/"pool.csv")
        for k,f in [(251000,"wide"),(251095,"34b"),(251041,"26flat")]:
            times = tuple(race(name,k,f)[0]["time"] for name in POOL)
            self.assertEqual(times,pool[k,f])
