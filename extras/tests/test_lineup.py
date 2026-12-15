"""Assignment of a shared winner must not produce an identical race pair."""
from unittest.mock import patch
import unittest

from tools import choose


class Assignment(unittest.TestCase):
    def setUp(self):
        self.plan = dict(cat=dict(race="A",teach="A"),walk=dict(race="B",teach="C"),
                         physics=dict(moon="P",ice="Q",leg="R",mix="S",common="T"))
        self.ranks = [dict(task=t, role="race", place=place, source=who)
                      for t,order in [("cat",["A","alias","D"]), ("walk",["B","E"])]
                      for place,who in reversed(list(enumerate(order,1)))]
        for mock in [patch.object(choose,"spec",side_effect=lambda task,src:(src,{"range_only":True})),
                     patch.object(choose,"sha",side_effect=lambda p:"A" if p=="alias" else p)]:
            mock.start()
            self.addCleanup(mock.stop)

    def test_share_with_lab_keep_race_distinct(self):
        c = choose.lineup(self.plan,self.ranks)
        b = c["broadcast"]
        for t, expected in (("cat",["Blitz","D","A"]), ("walk",["Walker","C","B"])):
            self.assertEqual([b["runners"][k][3] for k in b["events"][t]], expected)
            self.assertEqual(b["runners"][b["lab"][t]][3], self.plan[t]["teach"])
        self.assertEqual(c["cat"]["other"],{"reserve":"D"})
        self.assertEqual(c["walk"]["other"],{})
        self.assertEqual(set(c["physics"]["extra"]), {"slowSurvivor","fastSurvivor"})

    def test_no_distinct_source(self):
        with self.assertRaisesRegex(ValueError,"distinct"):
            choose.lineup(self.plan,[r for r in self.ranks if r["source"]!="D"])

    def test_one_record_for_secondary_survival_control(self):
        self.plan["physics"]["leg"]="physics8/open/2048"
        c=choose.lineup(self.plan,self.ranks)
        self.assertEqual(c["physics"]["extra"],{"slowSurvivor":["physics9/pace/128",["leg"]]})
