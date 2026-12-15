"""Unit checks on other development keys. The final Live roster is not required."""
import unittest
from unittest.mock import patch
from lengths import measure,ROOT
from protocol import CAMPS


class LiveLanes(unittest.TestCase):
    def test_short_cat_matches_400_action_loop(self):
        rows=[measure((c,81007,20)) for c in CAMPS]
        self.assertEqual(len({r['start'] for r in rows}),1)
        for r in rows:
            self.assertEqual(r['first20_m'],r['metres'])
            self.assertTrue(0<=r['inversion']<=1)

    def test_walker_control(self):
        import lineup
        import lengths
        path=ROOT/'live/reference/alternating.pt'
        stub={'cfg':{'survival':1.},'steps':[0,0,832*2048]}
        with patch.object(lineup,'has_walk',return_value=True), \
             patch.object(lineup,'walk_manifest',return_value=stub), \
             patch.object(lengths,'walk_manifest',return_value=stub), \
             patch.object(lineup,'receive',return_value=path), \
             patch.object(lengths,'receive',return_value=path):
            from meet import stages
            stages.cache_clear()
            a=measure(('Biped',81007,20))
            b=measure(('Biped',81007,40))
            stages.cache_clear()
        self.assertEqual(a['first20_m'],a['metres'])
        self.assertEqual(a['finish'],a['first20'])
        self.assertEqual(a['start'],b['start'])
        self.assertGreaterEqual(b['first20'],b['finish'])
        self.assertNotEqual(a['trace'],b['trace'])


if __name__=='__main__':
    unittest.main()

