"""Check Cat judging without training, archived starts or rendered video."""
import unittest

import numpy as np

from athlete_audit.cat_falls import FLY, FOOT, INVERTED, LIGHT_CONTACT, TRUNK, fall, states, summarize


def path(pitch, loads):
    n=len(pitch)
    x=np.arange(n+1)*.05
    return np.column_stack((x[:-1],x[1:],pitch,loads))


class CatFallTests(unittest.TestCase):
    def test_aerial_rotation_and_landing_do_not_count_as_a_fall(self):
        a=path([0., *([np.pi]*10), 0.], [[1.,0.,0.], *([[0.,0.,0.]]*10), [1.,0.,0.]])
        labelled=states(a,.1)
        self.assertEqual(labelled.tolist(), [FOOT]+[FLY]*10+[FOOT])
        result=summarize(a,.01,0.)
        self.assertEqual(result["jumps"],1)
        self.assertAlmostEqual(result["inverted_air_s"],.1)
        self.assertIsNone(result["primary"]["onset_s"])

    def test_short_scrape_and_light_trunk_contact(self):
        a=path([0.]*25, [[0.,0.,.15]]*9+[[0.,0.,0.]]+[[0.,0.,.01]]*15)
        labels=states(a,.1)
        self.assertEqual(labels.tolist(),[TRUNK]*9+[FLY]+[LIGHT_CONTACT]*15)
        self.assertEqual(fall(labels,10),(None,None))

    def test_sustained_support_failure_backdates_to_onset(self):
        a=path([0.]*4+[np.pi]*10+[0.]*3, [[1.,0.,0.]]*17)
        labels=states(a,.1)
        self.assertEqual(labels.tolist(),[FOOT]*4+[INVERTED]*10+[FOOT]*3)
        score=summarize(a,.01,0.)
        self.assertAlmostEqual(score["primary"]["onset_s"],.04)
        self.assertAlmostEqual(score["primary"]["confirmed_s"],.14)
        self.assertAlmostEqual(score["primary"]["metres"],.20)
        self.assertAlmostEqual(score["inverted_supported_m"],.50)

    def test_trunk_support_can_trigger_with_an_upright_torso_and_feet(self):
        a=path([0.]*10, [[.7,0.,.3]]*10)
        self.assertEqual(fall(states(a,.1),10),(0,10))


if __name__=="__main__":
    unittest.main()
