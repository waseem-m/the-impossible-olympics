"""Test protocol accounting without any new simulations or private records."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from tier1.collect import compact
from tier1.readout import HOME, COHORTS, unpack, compute, motor, opposition, E
from tier1.verify import verify
from tier1.portable import load, available


class Release(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp)/"demo.json.gz"
            for _ in range(2):
                compact({"alpha": [4.5, 6]}, fp)
            self.assertEqual(unpack(fp.parent, "demo"), {"alpha": [4.5, 6]})
            with self.assertRaises(AssertionError):
                compact({"beta": [3.]}, fp)

    def test_released_records(self):
        folder = HOME/"scores"
        choices = [x for x in COHORTS if (folder/(x+".json.gz")).exists()]
        self.assertIn("cat-sd1", choices)
        results = compute(folder, choices)
        verify(folder, results)
        for name in choices:
            d = unpack(folder, name)
            self.assertNotIn("/home/", json.dumps(d))
            self.assertNotIn("/mnt/", json.dumps(d))
            for r in d["records"]:
                b, st = d["body"], d["study"]
                f = load(st, b, r["seed"] or available(st, b)[0], r["arm"])
                self.assertEqual(f.digest, r.get("actor", r.get("athlete")))
        r = results["cat-sd1"]
        self.assertEqual(r["effects"]["kl-ppo/ordinary"]["blocks"], 4)
        self.assertEqual(r["effects"]["early-late/ordinary"]["blocks"], 1)
        self.assertEqual(r["levels"]["early"]["ordinary"]["all"]["finishes"], 75)
        self.assertEqual(r["levels"]["kl"]["ordinary"]["all"]["finishes"], 273)

    def test_partial_cohort(self):
        records = []
        for s in (3, 5, 7):
            for i, m in enumerate(("T1", "T5", "T6")):
                rows = [dict(key=k, event=e, survive=1, time=20, credited=1, inverted=0,
                             plan=[400, 0, 0, 0], applied=[400, 0, 0, 0],
                             reached=1, restored=1, response=2, recovery=3,
                             metres=1+(i*s if e in E[4:] else 6*i))
                        for k in range(6230000, 6230096) for e in E]
                records.append(dict(seed=s, arm=m, rows=rows))
        r = motor(dict(records=records, blocks=[3, 5, 7], eligible=[], study="running"))
        self.assertEqual(r["effects"]["T6-T5/dynamic"]["seeds"], [3, 5, 7])
        self.assertEqual(r["effects"]["T6-T5/specificity"]["effect"], -1.)
        self.assertIsNone(r["primary"]["R3"])

    def test_dead_starts(self):
        t = np.zeros((96, 3, 9, 10))
        t[:, :, :, 0] = 7.
        at_risk = np.zeros((96, 9), bool)
        at_risk[:4, :2] = True
        bank = dict(scores=t.tolist(), active=at_risk.tolist(), fixed=[0]*3,
                    state=[[8]*3]*96, clock=[[8]*3]*96, keys=list(range(6260000, 6260096)))
        out = opposition(dict(study="running", opponent={"1": bank}, eligible=[1]))
        self.assertFalse(out["passes"])
        self.assertEqual(out["opportunities"][0]["eligible"], 0)
        self.assertEqual(out["opportunities"][0]["issued"], [0., 0., 0.])
        self.assertEqual(out["learned"][0], 7.)


if __name__ == "__main__":
    unittest.main()
