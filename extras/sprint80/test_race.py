import csv
import unittest
import numpy as np
from sprint80.race import Lane, D, layout, adjudicate, race, outcome, score, ROOT
from sprint80.learn import opposition


class Rules(unittest.TestCase):
    def test_win(self):
        for t,win in [(None,0),(1899,1),(1900,1),(1901,.75),(2301,.25)]:
            vs=[1900,2000,None,2300]
            self.assertEqual(outcome(t,vs),win)
            self.assertEqual(outcome(t,vs[::-1]),win)
        self.assertEqual(outcome(None,[None]),0)
        with self.assertRaises(ValueError):
            outcome(1200,[])

    def test_counterexample(self):
        a,b = (dict(time=t,jumps=7) for t in [2400,1800])
        self.assertGreater(score("middle",a),.9*score("middle",b))
        self.assertLess(score("win",a,[2100]),.9*score("win",b,[2100]))

    def test_line(self):
        bars=[dict(jump=True,passed=1700,hit=-1)]*7
        self.assertEqual(adjudicate(bars,D,None)["time"],D)
        for line,fall in [(D,D),(D+1,None),(None,None),(1699,None)]:
            self.assertIsNone(adjudicate(bars,line,fall)["time"])
        for change in [dict(jump=False),dict(hit=1740,jump=False)]:
            bad=bars[:2]+[dict(bars[2],**change)]+bars[3:]
            self.assertEqual(adjudicate(bad,2000,None)["jumps"],2)
            self.assertIsNone(adjudicate(bad,2000,None)["time"])

    def test_lanes(self):
        r,e=race("gauge",251000,"wide")
        self.assertEqual(r["time"],1963)
        q=e.trace[:e.stop+1]
        self.assertTrue(np.all(q[:-1,0]-e.x0<80))
        self.assertGreaterEqual(q[-1,0]-e.x0,80)
        self.assertTrue(all(b["check"]<=e.line for b in e.detail))
        r2,a=race("gauge",251000,"wide")
        self.assertEqual(r,r2)
        np.testing.assert_array_equal(q,a.trace[:a.stop+1])

    def test_cues(self):
        x,e=race("vault",250100,"wide")
        y,f=race("vault",250100,"wide",40)
        self.assertEqual(e.bars,f.bars)
        self.assertEqual(x["reason"],"hit")
        at=np.where(e.trace[:e.stop,0]-e.x0>6.4)[0][0]
        np.testing.assert_array_equal(e.trace[:at],f.trace[:at])
        self.assertEqual([x for x,h in f.bars],list(range(10,71,10)))

    @unittest.skipUnless((ROOT/"pool.csv").exists(),"optional cache")
    def test_opponents(self):
        table=opposition(ROOT/"pool.csv")
        self.assertEqual(table[251000,"wide"],(2061,1955,2043,1963))
        self.assertEqual(len(table),672)
