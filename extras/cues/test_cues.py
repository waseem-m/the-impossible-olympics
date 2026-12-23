"""Targeted checks of intervention independence, matching, scoring and replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from cues import collect, field, single, stride, testbed as t


class Probe(unittest.TestCase):
    def test_inputs(self):
        # Position changes only what should be visible. Geometry stays empty.
        e = t.scene("cue12",411000)
        self.assertFalse(e.gates)
        e.t = 250
        e.data.qpos[0] = 3.
        a,b = (t.input_at(e,v,0) for v in ("cue8","cue12"))
        self.assertEqual(a[17],.75)
        self.assertAlmostEqual(b[17],5./6.)
        self.assertEqual(b[22],1)
        np.testing.assert_array_equal(np.flatnonzero(a!=b),[17])
        early = t.input_at(e,"before",1)
        late = t.input_at(e,"after",0)
        np.testing.assert_array_equal(early,b)
        np.testing.assert_array_equal(late[:22],b[:22])
        self.assertFalse(late[22:].any())
        self.assertFalse(t.input_at(e,"one-frame",1)[22:].any())
        self.assertEqual(len(t.scene("solid",411000).gates),3)

    def test_paired(self):
        with TemporaryDirectory() as d:
            path = stride.runner(d)
            cases = {v:t.integrate(path,411000,v) for v in t.BASIC+("solid","run","stride","race","later")}
            t.matched(cases)
            np.testing.assert_array_equal(cases["flat12"].poses,cases["later"].poses)
            t.audit_native(path,411000,"race",cases["race"])
            self.assertTrue(all(v>0 for v in t.margin(cases["stride"],411000)))
            a = cases["cue12"]
            for mot in (False,True):
                np.testing.assert_array_equal(stride.replay(411000,a,t.actor(path),mot),a.poses)
            # A perturbation before observation must fail.
            a.poses[3,2] += .01
            with self.assertRaises(AssertionError):
                t.matched(cases)

    def test_reconcile(self):
        data = single.compute(stride.FOLDER)
        self.assertEqual([r["native"] for r in data["original"]],[0,20,74])
        self.assertTrue(all(r["solid_equal"] and r["equal_trajectory"] and r["equal_actions"]
                            and not r["overlap"] for r in data["contact"]))
        review = single.read(stride.FOLDER/"reference.csv")
        u = next(r for r in review if r["unit"]=="128")
        u["success"] = str(1-int(u["success"]))
        with self.assertRaises(AssertionError):
            single.native(collect.inspect(stride.FOLDER/"first"),review)

    def test_differences(self):
        values = field.contrast(dict(flat8=2, flat12=1, cue8=3, cue12=6))
        self.assertEqual(tuple(values.values()),(1,5,-1,3,4))
        self.assertEqual(len(field.CELLS),112)
        self.assertEqual(len({t.layout("race",k) for k in field.KEYS}),6)


if __name__=="__main__":
    unittest.main()
