import tempfile
from pathlib import Path
import unittest
import numpy as np
import credit
from batch import read
from learning import run


class Scoring(unittest.TestCase):
    def test_bounded_commands_and_no_profitable_loop(self):
        q=np.array([0.,-2,0,3,4,1])
        pitch=np.array([0.,np.pi,0.,np.pi,0.,np.pi])
        u=np.ones((5,6))*1.5
        s,inv,cost,removed=credit.check_scores(q,pitch,u)
        np.testing.assert_array_equal(s["upright"],[-2,2,0,1,-3])
        np.testing.assert_allclose(s["distance"]-s["effort"],.03)
        self.assertTrue((s["upright"]<=s["distance"]).all())
        self.assertEqual(s["upright"][:2].sum(),0)
        for i,dx in enumerate(np.diff(q)):
            for kind in credit.TYPES:
                self.assertAlmostEqual(s[kind][i],credit.scoring(kind,dx,pitch[i+1],u[i].clip(-1,1)))

    def test_identical_first_episodes_and_control(self):
        with tempfile.TemporaryDirectory() as name:
            group=Path(name)
            old=run(group/"control","Atlas",1128,"PPO",.0003,.2,2)
            logged=[credit.train_to(group/k,1128,k,2) for k in credit.TYPES]
            self.assertEqual(old["final"],logged[0]["final"])
            for k in credit.TYPES:
                self.assertEqual(read(group/k/"first.json"),read(group/"distance/first.json"))
            self.assertEqual(len({d["final"] for d in logged}),3)
            self.assertEqual(len(credit.plan()["keys"]),12)


    def test_track_summary_schema_and_equal_group_weight(self):
        # Fixed and changing groups use different numbers of scripts.
        # The ice subset must serialize alongside both group summaries.
        raw=[]
        for track,group,distance in [('222','fixed',4),('000','fixed',8),('020','switch',24)]:
            raw.append(dict(seed=1,objective='distance',track=track,group=group,
                            **dict.fromkeys(credit.METRICS,distance)))
        tracks=credit.reduce_rows(raw,['seed','objective','track'],credit.METRICS)
        out=credit.grouped_scores(raw,tracks)
        self.assertEqual(len(out),4)
        for r in out:
            self.assertEqual(set(r),{'seed','objective','group',*credit.METRICS})
        self.assertEqual({r['group']:r['metres'] for r in out},
                         {'fixed':6.,'switch':24.,'overall':15.,'ice':4.})

