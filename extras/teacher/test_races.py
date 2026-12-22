"""Asymmetric head-to-head checks and schedule invariants for repeated practice."""
import unittest
import numpy as np
import torch

from teacher import duel as d,last_stride as step,overtime as o,rematch_scores as rem, stride_scores as ss


class Duel(unittest.TestCase):
    def test_rank(self):
        first = np.array([126,100,150,150,6001,200,6001])
        second = np.array([129,100,120,153,110,6001,6001])
        result = d.head_to_head(first,second)
        self.assertEqual([result[k] for k in ("wins","losses","ties","both_failed","joint")],[3,2,1,1,4])
        self.assertEqual((result["mean_ms"],result["median_ms"]),(12.,-3.))
        self.assertAlmostEqual(result["net"],1/7)
        self.assertAlmostEqual(result["pass_difference"],0.)
        self.assertIsNone(d.head_to_head(first[:1],second[-1:])["mean_ms"])

    def test_single_baseline(self):
        cube = dict(old=np.array([[[5,6001,9],[9,2,3]]]),new=np.array([
            [[4,8,7],[6,1,2]],[[4,6001,8],[6,1,2]]]))
        records = d.primary(cube,(("new","old","net"),("new","old","legal")),55,300)
        self.assertAlmostEqual(records[0]["estimate"],11/12)
        self.assertAlmostEqual(records[1]["estimate"],1/12)
        self.assertEqual(records[0]["positive"],2)
        self.assertEqual(records[1]["positive"],1)

    def test_identity_and_assignment(self):
        self.assertEqual(len(rem.assignments(*rem.settings(False)[:2])),6336)
        self.assertEqual(len(ss.ordering(o.SETS,2)),21)
        self.assertEqual(len(ss.ordering(o.SETS,None)),13)
        self.assertEqual(ss.experiment(None)[2][0],"student")
        self.assertEqual(ss.experiment(2)[2][0],"gain")
        plan = ss.settings(False)
        train = set().union(*(set(o.practice(j)) for j in plan[0]))
        self.assertEqual(len(train),8*24)
        self.assertFalse(train.intersection(plan[1]))
        self.assertFalse(set(rem.settings(False)[1]).intersection(plan[1]))
        class Record(dict):
            def __init__(self,m,k):
                super().__init__(method=m,skill="race",key=k,rep="",origin=ss.reset(k),status="pass",
                                 finish=5000,stop=5000,sweep="separated",success=1,prefix=3,jumps=3,
                                 steps=1250,hit=-1,fall=-1,trace="00"*32,actions="ff"*32)
        row = Record("early",42)
        bad = dict(Record("late",42),origin=ss.reset(43))
        for records in ([row,bad],[row,row]):
            with self.assertRaises(AssertionError):
                d.times(records,(0,),[42],("early","late"),())

    def test_offsets(self):
        original = step.draw([0,22],[7,15],3,7)
        compact = step.draw([0,7],[7,15],3,7)
        np.testing.assert_array_equal(np.where(original>=22,original-15,original),compact)
        self.assertTrue(np.all((0<=compact)&(compact<22)))

    def test_gain(self):
        transplanted = o.transplant()
        for k,(a,b) in enumerate(zip(o.gain(transplanted,2.),transplanted,strict=True)):
            expected = b if k<6 else 2.*b-transplanted[k-2]
            torch.testing.assert_close(a,expected)


if __name__=="__main__":
    unittest.main()
