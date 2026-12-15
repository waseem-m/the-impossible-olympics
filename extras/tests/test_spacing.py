"""The optional interval signal and the physical movement of barrier two."""
import json
import unittest

import numpy as np
from practice import ROOT
from running import Run,course

CFG=json.loads((ROOT/"design/spacing.json").read_text())


class Spacing(unittest.TestCase):
    def test_intervals(self):
        for name,cfg in CFG.items():
            sense=cfg["spacing"]
            e=Run(cfg)
            for offset in (6,9,12,14):
                original=course(91001,20,"high")
                obs,_=e.reset(options=dict(key=91001,second_gap=offset,height="high",gate=1))
                first=original[0][0]
                self.assertEqual(e.bars[0],original[0])
                self.assertEqual(e.bars[1][0]-first,offset)
                np.testing.assert_array_equal(np.diff([a for a,h in e.bars[1:]]),np.diff([a for a,h in original[1:]]))
                self.assertEqual([h for a,h in e.bars],[h for a,h in original])
                self.assertAlmostEqual(e.model.geom("gate1").pos[0]-e.x0,first+offset)
                self.assertFalse(obs[e.interval_start:].any())
                # The new interval becomes public only when the current
                # hurdle has passed. A near height remains a separate cue.
                e.next=1
                for gap in (offset-.55,4.4,3.61,3.59,2.1,0.):
                    e.data.qpos[0]=e.x0+first+offset-gap
                    e.cue=.1
                    low=e.obs()
                    e.cue=.4
                    high=e.obs()
                    self.assertEqual(not np.array_equal(low,high),gap<3.6)
                    slot=high[e.interval_start:].reshape(9,18)
                    if sense and gap>=3.6:
                        self.assertEqual(slot[:,17].sum(),1.)
                        self.assertEqual(np.argmax(slot[:,17]),offset-6)
                        np.testing.assert_array_equal(slot[offset-6,:17],high[:17])
                    else:
                        self.assertFalse(slot.any())
            e.close()

    def test_fractional_and_matching(self):
        for k in range(3):
            a,b=CFG[f"spacing/read{k}"],CFG[f"spacing/zero{k}"]
            self.assertEqual({j for j in a if a[j]!=b[j]},{"spacing"})
            old=dict(a)
            old.pop("spacing")
            x,y,z=Run(a),Run(b),Run(old)
            for e in (x,y,z):
                e.reset(options=dict(key=90104,first_x=10.5,height="high"))
                e.next=1
                e.data.qpos[0]=e.x0+11.5
            read,zero,base=x.obs(),y.obs(),z.obs()
            np.testing.assert_array_equal(read[:x.interval_start],base)
            np.testing.assert_array_equal(zero[:y.interval_start],base)
            self.assertFalse(zero[y.interval_start:].any())
            block=read[x.interval_start:].reshape(9,18)
            self.assertAlmostEqual(block[:,17]@np.arange(6,15),x.bars[1][0]-10.5)
            for e in (x,y,z):
                e.close()

    def test_same_trajectory_given_same_command(self):
        for k in range(3):
            e,f=(Run(CFG[f"spacing/{field}{k}"]) for field in ("read","zero"))
            x,_=e.reset(seed=5190)
            y,_=f.reset(seed=5190)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(e.bars,f.bars)
            for n in range(30):
                a=np.array([.15,-.6,.8,-.4,.5,1],dtype=np.float32)
                x,r,done,*_=e.step(a)
                y,s,other,*_=f.step(a)
                self.assertEqual((r,done),(s,other))
                np.testing.assert_array_equal(e.data.qpos,f.data.qpos)
                np.testing.assert_array_equal(e.data.qvel,f.data.qvel)
                if done:break
            e.close()
            f.close()

    def test_range_errors(self):
        for offset in (True,6.5,5,15):
            e=Run(CFG["spacing/read0"])
            with self.assertRaises(ValueError):
                e.reset(options=dict(key=91001,second_gap=offset))
            e.close()


if __name__=="__main__":
    unittest.main()

