from unittest import TestCase
import numpy as np

from choices import both as b, both_scores as bs, second


def example():
    values = {}
    for name in b.RUNNERS:
        # Use a large, paired nuisance trend across both axes.
        grid = np.arange(12*4,dtype=float).reshape(12,4)
        baseline = grid + (90 if name=="all" else 20)
        cells = {m:baseline.copy() for m in bs.ACTORS}
        for sig in second.SIGNALS:
            cells[sig,"new"] += -17 if name=="all" else 12
            cells[sig,"memory3"] += -16 if name=="all" else 1
        values[name] = cells
    return values


class Both(TestCase):
    def test_asymmetric_primary(self):
        _, rows = bs.contrasts(example(), draws=400)
        cases = {v["comparison"]:v for v in rows if v["primary"]}
        self.assertEqual(len(cases),3)
        for name, mean in (("retention",-1.), ("acquisition",16.), ("consolidation",5.)):
            self.assertEqual(cases[name]["mean_m"],mean)
            self.assertAlmostEqual(cases[name]["lower"],mean)
            self.assertEqual(cases[name]["passed"],1)
        self.assertEqual(rows[-1]["parents"],8)
        self.assertEqual(rows[-1]["mean_m"],0)

    def test_strict_retention(self):
        data = example()
        data["leg"]["reached","memory3"] += 1
        _, rows = bs.contrasts(data,draws=100)
        rec, = [v for v in rows if v["primary"] and v["comparison"]=="retention"]
        self.assertEqual(rec["lower"],-2.)
        self.assertEqual(rec["passed"],0)

    def test_crossed_axes(self):
        data = example()
        matrix = np.array([[1.,4.,8.],[2.,3.,2.]])
        samples = bs.out.bootstrap([matrix, matrix*3], draws=250)
        np.testing.assert_allclose(samples[:,0]*3,samples[:,1])
        self.assertGreater(samples[:,0].std(),.3)
        data["leg"]["reached","memory3"][:4] += 30
        _, rows = bs.contrasts(data,draws=300)
        sens, = [v for v in rows if v["comparison"]=="retention" and
                 v["group"]=="outside-pilot" and v["signal"]=="reached"]
        self.assertEqual(sens["mean_m"],-1.)
        self.assertEqual(sens["primary"],0)

    def test_no_announcement_after_fall(self):
        costs = np.array([[3., 4., 2., 2.], [1., 2., 3., 4.]])
        active = np.array([[True, True, False], [True]*3])
        table = b.c.Races(np.arange(2),costs,active,np.zeros((2,3,7)))
        np.testing.assert_array_equal(bs.foresight(table),[3, 0])

    def test_design(self):
        self.assertEqual(len(list(b.menu())),1344)
        for keys in (b.c.PRACTICE,b.c.SCHOOL,*b.repeated.KEYS.values(),b.track.SPLIT["challenge"]):
            self.assertTrue(set(b.KEYS).isdisjoint(keys))

    def test_identity_control(self):
        # Recompute the practice screen using the new twelve-seed reader.
        all_weights = b.load(b.ROOT/"fits")
        _, practice, _, fixed = second.data()
        records = {(x["signal"], x["method"]):x for x in b.refine.read_rows(second.DEST/"screen.csv")}
        for runner in b.RUNNERS:
            table = practice[runner]
            scores = bs.round_robin(all_weights,table,runner,fixed)
            for (signal, method), row in records.items():
                indices, metres, soft = scores[signal, method]
                self.assertAlmostEqual(metres[:4].mean(),float(row[runner+"_distance"]),places=8)
                self.assertAlmostEqual(soft[:4].mean(),float(row[runner+"_sample"]),places=6)
            for sig in second.SIGNALS:
                reference = "parent" if runner=="leg" else "new"
                np.testing.assert_array_equal(scores[sig, "routed"][0], scores[sig, reference][0])
                np.testing.assert_array_equal(scores[sig, "foresight"][0][0], bs.foresight(table))
