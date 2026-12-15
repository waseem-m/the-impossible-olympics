import unittest
from findings import alignment,alignment_summary


def row(k,h,peak,cross,at,when,task="walk"):
    return dict(task=task,key=str(k),source="x",label="paired",
                branch="mark"+str(h),pre=str(k),collision="0",reading_cm=str(h),
                crossing_gap=str(cross),peak_gap=str(peak),peak_at=str(at),cross=str(when),
                crossed=str(int(when>=0)))


class Timing(unittest.TestCase):
    def test_smaller_peak_more_height_at_crossing(self):
        [r]=alignment([row(1,12,.72,.13,420,305),row(1,40,.63,.42,380,320)])
        self.assertAlmostEqual(r["change"],29.)
        self.assertAlmostEqual(r["peak_change"],-9.)
        self.assertAlmostEqual(r["alignment"],38.)
        self.assertEqual(r["nearer_ms"],110)
        self.assertEqual(r["both"],1)

    def test_missing_gap_or_crossing(self):
        raw=[row(1,12,.2,0.,144,-1),row(1,40,.44,.11,149,155),
             row(2,12,0.,0.,200,210),row(2,40,.51,.5,190,194),
             row(3,12,.18,.17,140,137),row(3,40,.55,.4,123,132)]
        raw=[dict(r,task="cat") for r in raw]
        a,b,c=alignment(raw)
        self.assertIsNone(a["nearer_ms"])
        self.assertIsNone(b["nearer_ms"])
        self.assertEqual(c["nearer_ms"],-60)
        all_pairs,crossing=alignment_summary([a,b,c])
        self.assertEqual((all_pairs["n"],crossing["n"],all_pairs["timed"]),(3,2,1))
        self.assertEqual(crossing["ms12"],30)
        self.assertEqual(crossing["ms40"],90)
        self.assertAlmostEqual(all_pairs["change"],28.)
        for r in (all_pairs,crossing):
            self.assertAlmostEqual(r["change"],r["peak_change"]+r["alignment"])

    def test_mismatched_starts_rejected(self):
        x,y=row(1,12,.2,0.,144,-1),row(1,40,.47,.36,88,99)
        with self.assertRaises(AssertionError):
            list(alignment([x,dict(y,pre="wrong")]))
        with self.assertRaises(AssertionError):
            list(alignment([x,dict(y,collision="1")]))
        with self.assertRaises(AssertionError):
            list(alignment([x,dict(y,peak_gap=".1")]))

if __name__=="__main__":
    unittest.main()
