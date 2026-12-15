import unittest
from mc_extension import EXTRA,MC,bank,choose,FRESH,outer
from protocol import SEEDS, GRIDS, TIMING, starts


class HigherRates(unittest.TestCase):
    def test_new_keys(self):
        groups={k[0] for tag in TIMING for k in starts(tag)}
        self.assertEqual(len(set(bank())),12)
        self.assertTrue(groups.isdisjoint(k for k,_,_ in bank()))
        self.assertTrue(set(sum(SEEDS.values(),[])).isdisjoint(FRESH))
        for first in (True,False):
            for later in (True,False):
                self.assertEqual(sum((a<69)==first and (b>=165)==later for _,a,b in bank()),3)
        self.assertEqual(outer("PPO",FRESH[0],.0003,"check")["width"],.1)

    def test_ranking(self):
        trials=[]
        for k,s in enumerate(SEEDS["screen"]):
            for m in MC:
                for r in tuple(r for r,_ in GRIDS[m])+EXTRA:
                    score=0
                    if r==.003:
                        score=3+(-1)**k
                    if m=="MC" and r in (.006,.01):
                        score=3.
                    trials.append(dict(seed=s,method=m,rate=r,score=score))
        result,details=choose(trials)
        self.assertEqual(result,{"PPO":.0003,"MC":.006,"Baseline":.003})
        self.assertEqual(len(details),14)

