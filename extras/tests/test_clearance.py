"""Secondary interpolation checks must preserve the discrete-time verdict."""
import unittest

from tools.clearance import fold


def course(key, conditions, finish=True):
    sample = dict(task="cat", label="race", source="actor", key=key)
    flags = [conditions.get(i,"separated") for i in range(1,8)]
    bars = [dict(**sample, bar=i, verified=int(bool(s)), interpolation=s)
            for i,s in enumerate(flags,1)]
    return dict(**sample, jumps=sum(map(bool,flags)), finish=int(finish)), bars


class Sensitivity(unittest.TestCase):
    def test_flagged_races_and_jumps_have_different_denominators(self):
        trials = [course(11,{}),course(12,{1:"overlap",5:"overlap"}),
                  course(13,{1:"overlap",3:""}),course(14,{7:"unresolved"}),
                  course(15,{},False)]
        bars = [b for _,details in trials for b in details]
        row, = fold([r for r,_ in trials],reversed(bars))
        self.assertEqual((row["n"],row["all_seven"],row["also_separated"]),(5,3,1))
        self.assertEqual((row["flagged"],row["unresolved"]),(3,1))
        self.assertEqual(row["affected_starts"],"12 14")

    def test_bad_or_incomplete_bar_sequences(self):
        r, bars = course(10,{})
        for records in (bars[:-1],bars+[bars[0]],bars[:-1]+[dict(bars[-1],interpolation="")]):
            with self.assertRaises(AssertionError):
                fold([r],records)
