import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from academy.analysis import (TYPE,ARMS,SKILLS,STATUS,SAFETY,Review,duet,report,estimate,
                              sign_p,holm,crossed,retention)
from academy.examine import menu
from academy.tables import index,decode
from academy.book import chart_data


def mock(seed,arm,u,t,keys):
    d = np.zeros(len(keys),dtype=TYPE)
    d["arm"] = ARMS.index(arm)
    d["seed"] = seed
    d["unit"] = u
    d["key"] = keys
    d["skill"] = SKILLS.index(t)
    d["hit"] = d["fall"] = -1
    d["success"] = (np.arange(len(keys))<(30 if arm=="ramp" else 6))
    d["status"] = np.where(d["success"],5,2)
    d["prefix"] = d["success"]*3
    d["stop"] = 3333
    return d


class Analyses(unittest.TestCase):
    def test_pairs(self):
        a,b = [mock(1,m,128,"race",np.arange(6)) for m in ARMS[:2]]
        a["success"] = [0,0,1,1,1,1]
        b["success"] = [0,1,0,1,1,1]
        b["stop"][-2:] = [3500,3200]
        x = duet(a,b)
        self.assertEqual((x["win"],x["loss"],x["tie"],x["both_out"]),(2,2,1,1))
        self.assertEqual(x["both_valid"],3)
        a["key"][0] = 7
        with self.assertRaises(AssertionError):
            duet(a,b)

    def test_seed_uncertainty(self):
        self.assertEqual(sign_p([1.,1.,1.,1.]),2/16)
        self.assertEqual(sign_p([0.,0.,0.]),1.)
        self.assertEqual(sign_p([.2,-.2]),1.)
        np.testing.assert_allclose(holm([.12,.04,.33,.01]),[.24,.12,.33,.04])
        d = np.tile(np.arange(6),(4,4))
        np.testing.assert_allclose(crossed(d,draws=100),2.5)
        self.assertEqual(estimate([.2,.2,.2])["negative"],0)
        self.assertEqual(retention(.74,.01)["severe"],0)
        self.assertEqual(retention(.75,.25)["severe"],1)

    def test_native_row(self):
        r = dict(arm="run-first",unit="36",skill="stand",key="330000",stop="1500",
            fall="-1",hit="-1",status="miss",success="0",exposed="0",zone="0",steady="1",slow="0",
            rest="0",sweep="",audit="",metres="1.5",jumps="0",prefix="0",peak="0",apex="0",
            off="-1",land="-1",supports="0",leads="0",late="0",approach="",last_m="",exit="",mm="")
        a = np.array([decode(3301,r)],dtype=TYPE)
        z = report(a)
        self.assertEqual((z["outside"],z["unsteady"],z["fell"]),(1,0,0))
        self.assertIsNone(z["legal_s"])
        self.assertTrue(np.isnan(a["exit"][0]))
        with self.assertRaises(AssertionError):
            decode(3301,dict(r,rest="1"))

    def test_pipeline_with_constructed_cases(self):
        # Artificial counts exercise every table. No simulation result is read or written.
        seeds = [100,101]
        blocks = [mock(seed,a,u,t,k) for seed in seeds for a in ARMS
                  for (u,t),k in sorted(menu(a,seed).items())]
        arr = np.concatenate(blocks)
        self.assertEqual(len(index(arr)),len(blocks))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"toy.npz"
            np.savez_compressed(path,exam=arr,arms=ARMS,skills=SKILLS,status=STATUS,safety=SAFETY,
                                seeds=seeds,slots=256)
            result = Review(path)
            p = result.primary()
            self.assertAlmostEqual(p[0]["estimate"],.25)
            self.assertAlmostEqual(p[1]["estimate"],0.)
            histories,bursts = result.curves()
            self.assertEqual(len(histories),len(seeds)*7*7)
            self.assertEqual(sum(r["skill"]=="race" for r in bursts),16)
            self.assertEqual(set(r["change"] for r in bursts),{0.})
            self.assertTrue(all(v["change"]==0 for v in result.earlier()))
            self.assertGreater(len(result.contrasts(histories)),50)
            data = chart_data(result)
            self.assertEqual(data["arms"]["ramp"]["qual"],[30,30])
            self.assertEqual(data["arms"]["ramp"]["cleared"],[[30,30,30]]*2)
            self.assertEqual(data["arms"]["direct"]["finish"][1],[3333]*6+[0]*90)
            self.assertEqual(data["arms"]["ramp"]["heat"][0][-1][-1],24)
            self.assertEqual(data["arms"]["academy"]["lessons"]["stand"]["unit"],4)
            self.assertEqual(data["arms"]["revisit"]["lessons"]["stand"]["unit"],3)
            self.assertFalse(data["arms"]["direct"]["lessons"])


if __name__=="__main__":
    unittest.main()
