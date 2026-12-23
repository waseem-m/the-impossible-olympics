"""Tests for cross-interface evaluation and matching, without archived exam starts."""
import unittest

import numpy as np

from athlete_audit.benchmark import DISCOVERY, Lane, geometry_hash, reader, run_heat
from tier1.lane import schedule
from tier1.obstacles import Track, ordinary, card


class MatchedBench(unittest.TestCase):
    def test_native_adapter_matches_tier1_actor_view(self):
        # The legacy parent reader differs from Tier 1 only by the absence
        # of gauges on flat Biped ground.
        e=Lane("biped")
        try:
            key=DISCOVERY[0]
            tape,_,_=schedule("biped",key,"earth")
            z,_=e.reset(options={"key":key,"tape":tape})
            record=dict(body="biped", schema="legacy", view="",
                        recipe=dict(task="physics",parent=True))
            observe,_=reader(record,e,20,running=True)
            np.testing.assert_array_equal(observe(),z[:18])
        finally:
            e.close()

    def test_reset_after_altered_physics_matches_clean_reset(self):
        for body in ("cat","biped"):
            e=Lane(body)
            try:
                key=DISCOVERY[1]
                zero=np.zeros(6,dtype=np.float32)
                record=dict(body=body,schema="tier1",view="",recipe={})
                a=run_heat(e,lambda _:zero,record,key,"earth")
                run_heat(e,lambda _:zero,record,key,"ice")
                b=run_heat(e,lambda _:zero,record,key,"earth")
                self.assertEqual(a,b)
            finally:
                e.close()

    def test_clinic_reads_academy_and_visitor_features_from_same_state(self):
        e=Lane("biped")
        key=DISCOVERY[2]
        tape,_,_=schedule("biped",key,"moon")
        e.reset(options={"key":key,"tape":tape})
        try:
            initial=geometry_hash(e)
            rec=dict(body="biped",schema="standard",view="clinic:full",recipe=card("spring")["cfg"])
            see,_=reader(rec,e,20,running=True)
            x=see()
            base,_=reader(dict(rec,view="academy"),e,20,running=True)
            np.testing.assert_array_equal(x[:64],base())
            self.assertEqual(x.shape,(477,))
            self.assertEqual(geometry_hash(e),initial)
        finally:
            e.close()

    def test_hurdle_reader_does_not_change_model_or_state(self):
        for body, name in (("biped","spring"),("cat","vault")):
            t=Track(body,card(name)["cfg"])
            k=DISCOVERY[-1]
            t.begin(k,ordinary(body,k,"both"))
            initial=geometry_hash(t.e)
            for schema, recipe in (("tier1",{}),("legacy",card(name)["cfg"])):
                see,_=reader(dict(body=body,schema=schema,view="",recipe=recipe),t.e,
                             30 if body=="cat" else 12,running=False)
                self.assertTrue(np.isfinite(see()).all())
                self.assertEqual(geometry_hash(t.e),initial)


if __name__=="__main__":
    unittest.main()
