import unittest
from correction.archive_fixture import published
import numpy as np

from clinic import entry_scores as e,starting as st
from academy.exam import trial
from academy.projection import digest


class Entry(unittest.TestCase):
    def test_pairing(self):
        x = np.array([[230,630,6001,520],[150,210,6001,6001]])
        y = np.array([[240,6001,400,520],[150,214,6001,6001]])
        record = e.compare(x,y)
        self.assertEqual([record[k] for k in ("wins","losses","tie","both_failed","joint")],[3,1,2,2,4])
        self.assertAlmostEqual(record["mean_s"],-.007)
        self.assertAlmostEqual(record["median_s"],-.004)
        self.assertEqual(len(e.attempts(st.FULL)),8640)
        self.assertEqual(len(e.attempts(st.PILOT)),720)
        self.assertEqual(e.interval([np.full((2,3),.5)],100)[0].tolist(),[.5,.5])

    @published()
    def test_existing(self):
        original = e.references(st.PILOT)
        self.assertEqual(len(original),240)
        dataset = []
        for s,n,mark,k in e.attempts(st.PILOT):
            row = original[s,"academy",mark,k]
            dataset.append(e.slim((s,n,mark,k),row))
        tables = e.tables(dataset,st.PILOT)
        self.assertEqual(tables["summary"][4]["passes"],41)
        self.assertEqual(tables["summary"][0]["passes"],0)
        for r in tables["comparisons"]:
            self.assertEqual((r["wins"],r["losses"],r["joint"]),(0,0,41))

    def test_two_games(self):
        for source in st.OTHERS:
            with st.parent(source,3301) as (path,proof):
                self.assertEqual(proof["decisions"],0 if source=="fresh" else 12582912)
                key = 425004
                case = 3301,source,0,key
                _,r,_ = e.one((path,case))
                record,_,env = trial(path,"race",key)
                self.assertEqual(r["trace"],digest(env.trace[:record["stop"]+1]))
                self.assertEqual(r["stop"],record["stop"])
                self.assertEqual(r["success"],record["success"])


if __name__=="__main__":
    unittest.main()
