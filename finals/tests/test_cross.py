from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from learning import build, weights
from results import one_seed
from crossed import cross
from batch import records, read
from protocol import CAMPS
from rules import award,rank
import numpy as np


class TestCross(unittest.TestCase):
    def test_end_to_end(self):
        nets=[build(name,i+811,"PPO",.0001,.2) for i,name in enumerate(CAMPS)]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"smoke"
            p={c[0]:m.policy for m,c in zip(nets,CAMPS)}
            ids={k:weights(v) for k,v in p.items()}
            cross(0,p,ids,[(12345,48,184)],folder)
            stats=read(folder/"verified.json")
            assert stats["transposed_rejected"] and stats["branches"]==48
            assert len(records(folder/"effects.csv"))==30
            rows,meets,cells,rr,dd=one_seed(0,[(12345,48,184)],folder)
            assert [len(xs) for xs in (rows,meets,cells,rr,dd)]==[15,18,24,48,30]
        for m in nets:
            m.env.close()

    def test_ties(self):
        np.testing.assert_array_equal(award([5,5.004,4]),[2.5,2.5,1])
        np.testing.assert_array_equal(rank([11,11,8]),[1,1,3])
        np.testing.assert_array_equal(award([1,1,1]),[2,2,2])
        np.testing.assert_array_equal(award([1,1,3]),[1.5,1.5,3])
