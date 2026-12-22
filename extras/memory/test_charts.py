"""Validate complete paired grids, preserved denominators and the score scale."""
import unittest

import numpy as np

from memory import charts as c


class Figures(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(arm="coach",seed=s,unit=u,x=(s+u)/100)
                     for s in (1,2) for u in (4,8,12)]

    def cube(self,rows):
        return c.cube(rows,("coach",),(1,2),(4,8,12),"x",1)

    def test_seed_layout(self):
        data = self.cube(self.rows[::-1])
        np.testing.assert_allclose(data,[[[.05,.09,.13],[.06,.10,.14]]])
        self.assertEqual(c.scale_bound(data,1),.25)

    def test_incomplete_duplicate_bad_value(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[-1]],self.rows[:-1]+[dict(self.rows[-1],x=2.)]):
            with self.assertRaises(AssertionError):
                self.cube(rows)

    def test_historical_counts(self):
        rows = [r for r in c.read(c.OLD/"cells.csv") if r["skill"]=="race" and r["unit"]=="128"]
        matrix = c.cube(rows,c.HISTORY,range(3301,3317),(128,),"success",1)
        exact = [sum(int(r["pass"]) for r in rows if r["arm"]==a) for a in c.HISTORY]
        np.testing.assert_allclose(matrix[:,:,0].sum(axis=1)*96,exact,atol=1e-5)
        self.assertEqual(exact,[100,79,8,35,30,7,37])

    def test_schedules(self):
        from memory import study,baselines,longer
        self.assertEqual(study.SEEDS,c.BASE)
        self.assertEqual(study.CURVE,c.CHECKS)
        self.assertEqual(baselines.AGES,c.AGES)
        self.assertEqual(set(c.STUDY),set(study.ARMS))
        self.assertEqual(set(c.FIELD),set(study.ARMS)|set(baselines.ADDED))
        self.assertEqual(set(c.LENGTH),set(longer.ALL))


if __name__=="__main__":
    unittest.main()
