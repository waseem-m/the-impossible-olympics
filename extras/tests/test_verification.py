"""The lightweight archive checks must catch plausible, self-consistent mistakes."""
import csv
from pathlib import Path
import tempfile
import unittest

from tools.verify import score, barriers, champion


class Archive(unittest.TestCase):
    def test_recovery_uses_the_restoration_for_each_event(self):
        result = dict(event="leg", key=99, finish=1, changes=26, late=5, metres=59, goal=1,
                      x12=27, x14=31.5, x15=36, x17=44, x20=59, post2=4.5)
        score(result)
        with self.assertRaises(ValueError):
            score(dict(result, post2=31.5))
        with self.assertRaises(ValueError):
            score(dict(result, event="mix"))
        score(dict(result, event="mix", post2=8))
        with self.assertRaises(ValueError):
            score(dict(result, late=3))

    def test_rank_rejects_tie_reordering_and_mislabeled_help(self):
        r = dict(role="teach",source="A",actual12=6,actual26=7,actual40=6,under40=5,
                 demos=3,gap_cm=2,help=1,eligible=1,rising=6,place=1)
        b = dict(r,source="B",place=2)
        self.assertEqual(champion([r,b],["A","B"]),"A")
        for group in ([dict(r,place=2),dict(b,place=1)],
                      [dict(r,under40=6),b], [dict(r,gap_cm=0),b], [b,r]):
            with self.assertRaises(ValueError):
                champion(group,["A","B"])
        c = dict(b,demos=5,place=1)
        self.assertEqual(champion([dict(r,place=2),c],["A","B"]),"B")

    def test_centre_and_root_have_separate_scores(self):
        result = dict(event="pool", key=1, metres=5.5, root=5.25, root_bias=-.25,
                      rms_drift=.2, max_drift=.5)
        score(result)
        with self.assertRaises(ValueError):
            score(dict(result, metres=5.25))

    def test_unreached_bars_and_contact_matter(self):
        entry = dict(label="walker", level="high", event="walk", source="x", key="2")
        start = dict(entry, hits=1,clean=1,jumps=1)
        base = dict(entry, height=.4,hit=-1,passed=-1,clean=0,jump=0,stable=0,flight=0)
        rows = [dict(base,bar=i,x=i*10) for i in range(1,8)]
        rows[0].update(passed=222,clean=1,jump=1,stable=1,flight=.12)
        rows[1].update(hit=417,passed=438)
        with tempfile.TemporaryDirectory() as where:
            def test(data):
                with (Path(where)/"bars.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f,fieldnames=data[0].keys())
                    w.writeheader()
                    w.writerows(data)
                return barriers(Path(where),[start])
            self.assertEqual(len(test(rows)),7)
            for bad in (rows[:-1], rows + [rows[-1]], [dict(rows[0],hit=121)] + rows[1:],
                        [dict(rows[0],flight=.079)] + rows[1:]):
                with self.assertRaises(ValueError):
                    test(bad)
