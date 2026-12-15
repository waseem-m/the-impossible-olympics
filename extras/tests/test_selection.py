"""Test selection logic on deliberately asymmetric examples, with no evaluation data."""
import unittest
from tools.shortlist import decisions,inputs
from running import EVENTS


class Sample(unittest.TestCase):
    def setUp(self):
        self.cases={"cat":{"race":["cat-a","cat-b"],"teach":["cat-a","cat-b"]},
                    "walk":{"race":["walk-b","walk-a"],"teach":["walk-a","walk-b"]},
                    "physics":{"common":["common-a","common-b"],"leg":["common-b","leg-a"]}}
        self.keys=[90111,90112]
        self.races=[]
        self.tests=[]
        for k in self.keys:
            for t in ("cat","walk"):
                for j,s in enumerate(self.cases[t]["teach"]):
                    self.races.append(dict(task=t,source=s,level="high",key=k,hits=0,all_jumps=0,
                            jumps=3+(t=="cat" and j==0),metres=25,clean=3,finish=0))
                    self.tests.append(dict(task=t,source=s,key=k,marker40=30,marker12=12,
                        actual12=1,actual26=1,actual40=1,under40=0,all_cross=1,
                        one_cm_up=j or k==self.keys[0],all_jumps=1))
            for j,s in enumerate(("common-a","common-b","leg-a")):
                for w in EVENTS if j<2 else ["leg"]:
                    finish=int((j==0 and w!="leg") or j==1 and w=="leg")
                    self.races.append(dict(task="physics",source=s,event=w,key=k,finish=finish,
                                           goal=0,metres=45 if j!=2 else 75))

    def run_case(self):
        return decisions(self.cases,self.races,self.tests,keys=self.keys)[1]

    def test_better_race_different_teacher(self):
        self.assertEqual(self.run_case(),{
            "cat":dict(race="cat-a",teach="cat-b"),
            "walk":dict(race="walk-b",teach="walk-b"),
            "physics":dict(common="common-a",leg="common-b")})

    def test_no_eligibility_without_real_advantage(self):
        for r in self.tests:
            if r["source"]=="cat-b":
                r["under40"]=1
        self.assertEqual(self.run_case()["cat"]["teach"],"cat-a")

    def test_no_eligibility_without_lift(self):
        for r in self.tests:
            if r["source"]=="walk-b":
                r["marker40"]=8
        self.assertEqual(self.run_case()["walk"]["teach"],"walk-a")

    def test_no_success_for_missing_crossing(self):
        for r in self.tests:
            if r["source"]=="walk-b":
                r["all_cross"]=0
        self.assertEqual(self.run_case()["walk"]["teach"],"walk-a")

    def test_one_run_per_world(self):
        table,_=inputs(self.cases)
        self.assertEqual([x[3] for x in table if x[0]=="common-b"],[list(EVENTS)])
        self.races.pop(0)
        with self.assertRaises(AssertionError):
            self.run_case()

