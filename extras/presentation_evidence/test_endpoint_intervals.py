"""Synthetic, isolated tamper tests for the independent endpoint arithmetic checks."""
import unittest

from .safety import Hold
from .test_endpoint_stats import PYTHON, project_test


def times():
    # Each pair has mixed outcomes and enough joint support, with different seed means.
    return [[[None if (i+seed+arm)%11==0 else 5.+((i*(arm+1)+seed)%5)/4+seed/8
              for i in range(32)] for arm in range(3)] for seed in range(3)]


@unittest.skipUnless(PYTHON.is_file(), "Private numerical environment required")
class EndpointIntervals(unittest.TestCase):
    @project_test
    def test_interval_bound_tampering(self):
        from . import endpoint_stats as s
        raw=times()
        tables=s.cell(raw,24)
        s.verify(raw,24,tables)
        fields=(("completion_pct","finisher_mps"),
                ("change_pp","delta_seconds","delta_mps","change_pct"),
                ("delta_mps","change_pct"))
        for i,(table,names) in enumerate(zip(tables,fields,strict=True)):
            for j in (0,11):  # First seed and last contrast's aggregate.
                for field in names:
                    for side in ("_lo","_hi"):
                        key=field+side
                        with self.subTest(table=i,row=j,key=key):
                            original=table[j][key]
                            self.assertIsNotNone(original)
                            table[j][key]=original+0.25
                            with self.assertRaises(Hold):s.verify(raw,24,tables)
                            table[j][key]=original
        tables[0][7]["completion_pct_hi"]=None
        with self.assertRaises(Hold):s.verify(raw,24,tables)

    @project_test
    def test_interval_suppression_and_shared_draws(self):
        import numpy as np
        from unittest.mock import patch
        from . import endpoint_stats as s
        # Above the support threshold but the first registered draw misses all finishers.
        first=np.random.default_rng(648).integers(96,size=96)
        keys=sorted(set(range(96))-set(first))[:20]
        self.assertEqual(len(keys),20)
        for n in (19,20):
            raw=[[[6.]*96,[5.]*96,[4.]*96] for _ in range(3)]
            raw[0][0]=[6. if i in keys[:n] else None for i in range(96)]
            tables=s.cell(raw,48)
            s.verify(raw,48,tables)
            self.assertEqual(tables[1][0]["supported"],n==20)
            for i,field in ((0,"finisher_mps"),(1,"delta_seconds"),(1,"delta_mps"),
                            (2,"delta_mps"),(2,"change_pct")):
                for j in (0,3):
                    row=tables[i][j]
                    for side in ("_lo","_hi"):
                        self.assertIsNone(row[field+side])
                        row[field+side]=0.
                        with self.assertRaises(Hold):s.verify(raw,48,tables)
                        row[field+side]=None
        # A plausible but different bootstrap schedule must fail the independent replay.
        raw=times()
        with patch.object(s,"design",return_value=np.ones((2001,32))):
            with self.assertRaises(Hold):s.verify(raw,24,s.cell(raw,24))

    @project_test
    def test_joint_outcome_redistribution(self):
        from . import endpoint_stats as s
        raw=times()
        tables=s.cell(raw,24)
        s.verify(raw,24,tables)
        for i,row in enumerate(tables[1]):
            for take,give in (("faster","slower"),("slower","tied"),("tied","faster")):
                with self.subTest(row=i,transfer=(take,give)):
                    self.assertGreater(row[take],0)
                    row[take]-=1
                    row[give]+=1
                    self.assertEqual(row["joint"],row["faster"]+row["slower"]+row["tied"])
                    with self.assertRaisesRegex(Hold,"Joint outcomes"):s.verify(raw,24,tables)
                    row[take]+=1
                    row[give]-=1
