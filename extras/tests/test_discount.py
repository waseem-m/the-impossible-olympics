"""Centres and reward offsets on matched swimming tapes."""
from unittest import TestCase
import numpy as np
from tools.discount import ALL,SEEDS,jobs,geometry,shape,score,summaries


class Swimming(TestCase):
    def test_frames_have_equal_mass_midpoints(self):
        self.assertEqual(geometry(),161)
        q=np.array([[2.,3.,0.,0.,0.],[2.,3.,0.,np.pi/2,0.]])
        points,centre=shape(q)
        np.testing.assert_allclose(centre[0],q[0,:2])
        np.testing.assert_allclose(points[0,:,0],[3.5,2.5,1.5,.5])
        np.testing.assert_allclose(centre[1],[2+2/3,3-2/3])

    def test_early_rotation_can_pay_without_final_offset(self):
        body=np.array([0.,.1,.11,.2])
        root=np.array([0.,.9,.31,.2])
        costs=np.array([.01,.05,.001])
        undisc=score(body,root,costs,1.)
        self.assertAlmostEqual(undisc["offset"],0.)
        self.assertAlmostEqual(undisc["score_body"],.139)
        small=score(body,root,costs,.5)
        self.assertAlmostEqual(small["during"],.45)
        self.assertAlmostEqual(small["score_root"]-small["score_body"],.45)
        self.assertEqual(small["terminal"],0.)

    def test_moving_endpoint_contributes_with_its_time_weight(self):
        body=np.zeros(501)
        root=np.r_[np.zeros(500),-1.25]
        result=score(body,root,np.zeros(500),.99)
        self.assertAlmostEqual(result["terminal"],-1.25*.99**499)
        self.assertEqual(result["during"],0.)

    def test_pairs_use_five_training_seeds_once(self):
        from tools.discount import METRICS
        raw=[]
        for i,g,t,src in jobs():
            for k in (11,15):
                for d in ALL:
                    value=float(i-11010)*(t=="body")+100*(g==1)+k
                    raw.append(dict(seed=i,training=g,objective=t,source=src,key=k,
                               discount=d,**{s:value for s in METRICS}))
        data,pairs=summaries(raw,[11,15])
        self.assertEqual(len(data),40)
        for a in pairs:
            if a["question"]=="body_minus_root":
                self.assertEqual(a["difference"],3.)
                self.assertEqual(a["maximum"],5.)
                self.assertEqual(a["minimum"],1.)
            else:
                self.assertEqual(a["difference"],100.)
        with self.assertRaises(AssertionError):
            summaries(raw[:-1],[11,15])

    def test_first_batch_per_seed_stays_identical_before_advantage(self):
        from pathlib import Path
        import json
        from tests.evidence import DATA as OUT
        checked=0
        for seed,g,point,src in jobs():
            if g!=1.:
                continue
            prev=next(p for i,s,t,p in jobs() if s==.99 and t==point and i==seed)
            a,b=[OUT/Path(k).parent/"first.json" for k in (src,prev)]
            if not a.exists() or not b.exists():
                self.skipTest("needs all ten paired runs")
            one,two=map(lambda f:json.loads(f.read_text()),(a,b))
            self.assertEqual({k for k in one if one[k]!=two[k]},{"advantages","returns"})
            checked+=1
        self.assertEqual(checked,len(SEEDS)*2)

