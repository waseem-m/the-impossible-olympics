"""An independently reconstructed motor effect must match the branch analysis."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from batch import read
from crossed import cross
from learning import build, weights
from protocol import CAMPS
from replicate import locked, direct, new_bank, SPEC
from results import one_seed


class ReplicationTests(unittest.TestCase):
    def test_keys(self):
        bank=new_bank()
        self.assertEqual(read(SPEC)["timing"],bank)
        self.assertEqual(len(set(k for k,_,_ in bank)),32)
        self.assertTrue(all(48<=a<=88 and 144<=b<=184 for _,a,b in bank))
        for early in (False,True):
            for short in (False,True):
                self.assertEqual(8,sum((a<=68)==early and (b<=164)==short for k,a,b in bank))

    def test_lock_enforces_previous_selection(self):
        # Exercise the gate before any training has happened in this checkout.
        with TemporaryDirectory() as tmp, patch("replicate.DATA",Path(tmp)):
            choice=Path(tmp)/"advance"/"choice.json"
            choice.parent.mkdir()
            with self.assertRaises(FileNotFoundError):
                locked()
            choice.write_text('{"PPO":2}')
            with self.assertRaises(AssertionError):
                locked()
            choice.write_text('{"PPO":3}')
            self.assertEqual(locked(),read(SPEC))

    def test_independent_primary(self):
        # A larger value for Jolt on the two fixed races must LOWER the estimate.
        vals={"000":2,"333":6,"030":7,"303":10}
        rows=[dict(start=1,track=k,camp=c,finish=12+(v if c=="J" else 0))
              for k,v in vals.items() for c in "AJ"]
        self.assertEqual(direct(rows[::-1],1),4.5)
        with self.assertRaises(AssertionError):
            direct(rows[:-1]+[rows[0]],1)

    def test_reduced_bank(self):
        nets=[build(c,8002+i,"PPO",.0003,.2) for i,c in enumerate(CAMPS[1:])]
        bank=[(10137,76,146)]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"tiny"
            p={c[0]:m.policy for m,c in zip(nets,CAMPS[1:])}
            ids={k:weights(v) for k,v in p.items()}
            cross(0,p,ids,bank,folder,pair_only=True)
            self.assertTrue(read(folder/"verified.json")["transposed_rejected"])
            blocks,meets,cells,natural,more=one_seed(0,bank,folder,pair_only=True)
            self.assertEqual([len(x) for x in (blocks,meets,cells,natural,more)],[15,0,24,20,30])
            t=next(r["T"] for r in blocks if r["event"]=="Sleepy" and r["cut"]=="finish")
            self.assertAlmostEqual(direct(natural,1),t,places=12)
        for m in nets:
            m.env.close()
