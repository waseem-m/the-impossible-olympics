"""Pure clock and integrity tests plus optional local, metadata-only archive checks."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

from presentation_evidence import roster


def fixture(uid='cat-study-40011-blitz', event='cat-running', clock=256):
    entry = dict(id=uid, event=event, clock=clock, evaluation=roster.VERSION,
                 sha256='a'*64, record=dict(body=event.split('-')[0], checksum='a'*64),
                 interface_verified=True)
    return dict(entry, row_sha256=roster._digest(entry))


class NativeClock(unittest.TestCase):
    def test_original_and_crossover(self):
        for row in (fixture(), fixture('cat-hurdles-blitz', 'cat-hurdles', 400)):
            n = row['clock']
            sense = roster.native_adapter(row, tuple)
            obs = list(range(21))
            for t in range(n+10):
                value = sense(obs)
                self.assertEqual(value[:20], tuple(range(20)))
                self.assertEqual(value[20], max(0, 1 - t/n) if n == 256 else max(0, n-t)/n)
            self.assertEqual(obs, list(range(21)))
            self.assertEqual(roster.native_adapter(row, tuple)(obs)[20], 1.0)
            with self.assertRaises(ValueError):
                sense(obs[:-1])

    def test_normalized_and_registered_views_unchanged(self):
        for uid, event, n in [('cat-endurance-101-blitz', 'cat-running', 400),
                              ('biped-walker3-final', 'biped-running', 2500),
                              ('cat-hurdles-gauge', 'cat-hurdles', 600),
                              ('biped-hurdles-spring', 'biped-hurdles', 1500)]:
            # Neither rescale a normalized clock nor remove Spring's trained floor.
            self.assertIs(roster.native_adapter(fixture(uid, event, n), tuple), tuple)

    def test_reject_wrong_clock_or_actor_even_with_new_fingerprint(self):
        for row in (fixture(clock=400), dict(fixture(), sha256='b'*64),
                    dict(fixture(), interface_verified=False), dict(fixture(), evaluation='v1')):
            with self.assertRaises(ValueError):
                roster.verify_entry(row)
            row['row_sha256'] = roster._digest({k:v for k,v in row.items() if k!='row_sha256'})
            with self.assertRaises(ValueError):
                roster.verify_entry(row)


WORKSPACE = Path(__file__).resolve().parents[3]


@unittest.skipUnless((WORKSPACE/'rl-correction-local'/roster.VERSION/'lineage.json').is_file(),
                     'Private workspace artifacts not present')
class ReleasedInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = roster.build(WORKSPACE)['entries']
        cls.by_id = {r['id']: r for r in cls.entries}

    def test_population_and_aliases(self):
        self.assertEqual(len(self.by_id), 81)
        self.assertEqual(len({r['sha256'] for r in self.entries}), 77)
        self.assertEqual(Counter(r['event'] for r in self.entries), roster.EXPECTED)
        for r in self.entries:
            roster.verify_entry(r)
            self.assertTrue(r['provenance'])
        a, b = [self.by_id['biped-stride-'+v] for v in ('walk', 'physics')]
        self.assertEqual(a['sha256'], b['sha256'])
        self.assertEqual(a['id'], b['alias_of'])
        self.assertNotEqual(a['record']['recipe'], b['record']['recipe'])
        self.assertEqual(self.by_id['biped-walker3-selected']['update'], 512)
        self.assertEqual(self.by_id['biped-walker1-selected']['update'], 832)
        self.assertEqual(self.by_id['cat-endurance-101-blitz']['sha256'],
                         self.by_id['cat-hurdles-blitz']['sha256'])

    def test_paired_design(self):
        study = [r for r in self.entries if r.get('comparison') == 'original-12.8']
        self.assertEqual({(r['seed'], r['arm']) for r in study},
                         {(s,a) for s in range(40011,40124,16) for a in roster.CATS})
        for body, seeds in [('cat', roster.CAT_SEEDS), ('biped', roster.BIPED_SEEDS)]:
            match = [(r['seed'], r['tier1_arm']) for r in self.entries
                     if r.get('tier1_arm') and r['event']==body+'-running']
            self.assertCountEqual(match, [(s,a) for s in seeds for a in ('T1','T5','T6')])
        v2 = [r for r in self.entries if r['source_version'] == roster.VERSION]
        self.assertEqual(len(v2), 7)
        self.assertEqual({r['decisions'] for r in v2 if r['comparison']=='geometry'}, {1572864})
        self.assertEqual(self.by_id['biped-hurdles-living']['seed'], 74112)
        self.assertEqual(self.by_id['biped-hurdles-living']['optimizer_seed'], 84112)

    def test_substitution_fails_closed(self):
        original = roster._read
        def changed(p):
            obj = original(p)
            if p.name == 'policy-1572864.json':
                obj['sha'] = '0'*64
            return obj
        with patch.object(roster, '_read', changed), self.assertRaisesRegex(ValueError, 'geometry'):
            roster.build(WORKSPACE)


if __name__ == '__main__':
    unittest.main()
