"""Elapsed time and overlap should work with simultaneous and staggered fits."""

from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from academy.workload import check, totals, STUDIES


def run(start, stop):
    return dict(begin=start, end=stop, decisions=600)


class Times(unittest.TestCase):
    def test_zero_and_boundary(self):
        r = totals([run(0.0, 3.0), run(1.0, 5.0), run(3.0, 4.0)])
        self.assertEqual(
            (r["peak_1s"], r["wall_s"], r["fits_mean"], r["decisions_s"]), (2, 5, 1.6, 360)
        )
        at_twenty = totals([run(3.0, 8.0)] * 19 + [run(7.0, 10.0), run(10.0, 12.0)])
        self.assertEqual(at_twenty["at_least_20_s"], 1.0)
        self.assertEqual(at_twenty["peak_1s"], 20)

    def test_gaps(self):
        r = totals([run(2.0, 4.0), run(10.0, 12.0)])
        self.assertEqual((r["peak_1s"], r["fits_mean"], r["decisions_s"]), (1, 0.4, 120))

    def test_handoff_timestamp_skew(self):
        r = totals([run(0.0, 3.0), run(2.999, 6.0), run(0.0, 6.0)])
        self.assertEqual(r["instantaneous_overlap"], 3)
        self.assertEqual(r["peak_1s"], 2)
        self.assertEqual(r["above_peak_1s_duration_s"], 0.001)
        # The same jobs have to be in flight for the whole second.
        r = totals([run(0.0, 2.0), run(0.0, 0.6), run(0.6, 1.2)])
        self.assertEqual(r["instantaneous_overlap"], 2)
        self.assertEqual(r["peak_1s"], 1)

    def test_overlap_complete(self):
        doc = {"jobs": []}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, n in STUDIES.items():
                li = ["arm,seed,decisions,seconds"]
                batch = []
                for i in range(n):
                    record = run(i * 0.75, i * 0.75 + 1)
                    record.update(group=name, student=f"test-{i}", complete=1)
                    batch.append(record)
                    li.append(f"test,{i},600,1")
                (folder / (name + "-ledger.csv")).write_text("\n".join(li))
                doc[name] = totals(batch)
                doc["jobs"].extend(batch)
            doc["combined"] = totals(doc["jobs"])
            check(doc, folder)
            doc["jobs"][-1]["decisions"] += 1
            with self.assertRaises(AssertionError):
                check(doc, folder)
