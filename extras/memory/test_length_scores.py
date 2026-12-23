"""Synthetic audits. No doubled careers are examined for these tests."""
from unittest import TestCase

from memory import long_exams as exam, length_scores as l
from memory.longer import ALL, COMMON, plan, tests, preparation


def row(s,a,u,t,k):
    return dict(seed=str(s),arm=a,unit=str(u),skill=t,key=str(k),status="fall",
                success="0",fall="44",hit="-1",stop="44",sweep="",audit="",exposed="0",
                metres=".5",prefix="0",jumps="0",finish="",zone="",slow="",steady="",rest="0")


class Allocation(TestCase):
    def test_common_prefix(self):
        for a in exam.STOCK:
            self.assertEqual(exam.unchanged_slots(a,4101),96 if a=="progressive" else 192)
        self.assertEqual(plan("progressive")[96],"low")

    def test_long_age_and_interpolation(self):
        tag = (4101,"extended-coach",256,"race",411001)
        sample = row(*tag)
        self.assertIsInstance(l.validate(sample,tag),dict)
        with self.assertRaises(AssertionError):
            l.validate(dict(sample,unit="0"),tag)
        for u in (64,256):
            trial = dict(sample,status="pass",unit=str(u),success="1",fall="-1",stop="4200",finish="4200",
                         metres="24.0",prefix="3",jumps="3")
            case = tag[:2]+(u,)+tag[3:]
            with self.assertRaises(AssertionError):
                l.validate(trial,case)
            l.validate(dict(trial,sweep="separated"),case)

    def test_area(self):
        y = [0.]*len(COMMON)
        self.assertIsNone(l.progress(y,y)["first"])
        y[1] = y[3] = y[4] = .25
        result = l.progress(y,y)
        self.assertEqual(result["first"],16*l.UNIT)
        self.assertEqual(result["sustained"],64*l.UNIT)
        self.assertEqual(result["success_area"],.75/16)
        y[3] = 0.
        self.assertIsNone(l.progress(y,y)["sustained"])

    def test_match_age_and_exposure(self):
        practice,cells = {},{}
        for s in (1,2):
            for a in ALL:
                for (slot,t),keys in sorted(tests(a).items()):
                    u = slot//3
                    practice[s,a,u] = dict(std=.25,saturation=.1,lr=.0002)
                    cells[s,a,u,t] = [row(s,a,u,t,k) for k in keys]
        fake = cells[1,"extended",192,"race"][0]
        fake.update(status="pass",success="1",fall="-1",stop="4150",finish="4150",
                    metres="24.01",prefix="3",jumps="3",sweep="separated")
        tables = l.compute((1,2),[],practice,cells)
        self.assertEqual(len(tables["curves"]),2*6*17)
        self.assertEqual(len(tables["learning"]),2*(2+4*6))
        self.assertTrue(all(r["n"]==24 for r in tables["curves"]))
        self.assertTrue(all(r["n"]==96 for r in tables["major"]))
        for r in tables["exposure"]:
            self.assertEqual(r["full_units"]+preparation(r["arm"]),r["unit"])
        x = next(r for r in tables["contrasts"] if r["arm"]=="extended" and r["unit"]==192 and
                 r["question"]=="allocation" and r["metric"]=="success")
        self.assertAlmostEqual(x["estimate"],1./192)
        self.assertEqual(x["positive"],1)
        self.assertEqual(x["reference"],"plain")
