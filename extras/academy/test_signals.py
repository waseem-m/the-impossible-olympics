import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from academy.signals import run,summary
from academy.rates import paired,unpack
from academy.examine import ARMS


class Commands(unittest.TestCase):
    def test_instruction_is_the_only_input_change(self):
        inputs = []
        def silent(x):
            inputs.append(x.copy())
            return np.zeros(6)
        with patch("academy.signals.actor",return_value=silent):
            a,x,_,_ = run(Path(),0,False)
            red = np.array(inputs)
            inputs.clear()
            b,y,_,_ = run(Path(),0,True)
            green = np.array(inputs)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(x,y)
        self.assertTrue(np.all(red[:,18]==1))
        self.assertTrue(np.all(green[:,18:20]==0))
        self.assertTrue(np.any(abs(red[:,19])>0))
        red[:,18:20] = 0
        np.testing.assert_array_equal(red,green)

    def test_combine_same_starts(self):
        rows = [dict(seed=1,unit=12,arm="a",key=i,both=0,red=i,green=1-i,left=0,
                     red_fall=0,green_fall=0,change=1.,movement=-1.) for i in (0,1)]
        table,_ = summary(rows,[1],[12],["a"],range(2))
        self.assertEqual([table[0][m] for m in ("red","green","both")],[.5,.5,0.])
        with self.assertRaises(AssertionError):
            summary(rows[::-1],[1],[12],["a"],range(2))

    def test_interaction(self):
        def scores(which):
            return unpack([dict(arm=a,seed=10,key=i,skill="race",success=int(a==which),
                      prefix=1,hit=4,fall=-1) for a in ARMS for i in range(3)],[10],range(3))
        p = paired(scores("academy"),scores("direct"),[10])
        fields = {r["arm"]:r["difference_of_differences"] for r in p if r["metric"]=="legal"}
        self.assertEqual(fields["academy"],-2.)
        self.assertEqual(fields["direct"],0.)
        self.assertEqual(fields["revisit"],-1.)


if __name__=="__main__":
    unittest.main()
