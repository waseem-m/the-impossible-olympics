"""Guardrails for equal allocations, discovery, and held-out promotion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import csv

from hpo import design, queue
from hpo.fit import normalized_obs
from hpo.score import comparison, paired, worker
from tier1.common import save
import numpy as np


def race(key, case, metres, survive=1):
    return dict(key=key,case=case,metres=metres,survive=survive,physics="matched",start=str(key),time=20.)


class CampaignTests(unittest.TestCase):
    def test_registered_allocations_and_rollouts(self):
        for b in design.initial_blocks()+list(design.mechanism_blocks()):
            rows=design.lanes(b)
            for cfg in b["recipes"].values():
                n=cfg["steps"]*cfg["lanes"]
                self.assertEqual(n%cfg["batch"],0,b["id"])
                self.assertTrue(all(age%n==0 for age in design.milestones(b["family"],b["end"])),b["id"])
            self.assertEqual(len({i for _,_,_,_,i in rows}),len(rows))
            if len(b["methods"])==2:
                left,right=[{(label,seed) for m,label,_,seed,_ in rows if m==method} for method in b["methods"]]
                self.assertEqual(left,right)

    def test_sobol_sequence_is_repeatable_and_has_unconditional_fallback(self):
        for f in design.BASE:
            prefix=list(design.sobol(f,52))
            self.assertEqual(prefix[48:],list(design.sobol(f,4,skip=48)))
            self.assertEqual(len({design.digest(r) for r in prefix}),52)
            cap=design.RANGES["fresh_lr_multiplier"] if f in ("running","hurdle") else design.RANGES["warm_lr_multiplier"]
            self.assertTrue(all(cap[0]<=r["lr_mult"]<=cap[1] for r in prefix))
            self.assertTrue(all(r["steps"]*r["lanes"]%r["batch"]==0 for r in prefix))
        reg={f:list(design.sobol(f,48)) for f in design.BASE}
        self.assertEqual({b["family"] for b in queue.next_sobol([],reg)},set(design.BASE))

    def test_native_schedule_does_not_rebase_on_a_rung(self):
        self.assertAlmostEqual(design.rate("running",design.recipe("running"),3_000_000),1e-4)
        self.assertAlmostEqual(design.rate("running",design.recipe("running"),18_000_000),1e-5)
        self.assertAlmostEqual(design.rate("hurdle",design.recipe("hurdle"),12_582_912),4e-5)
        self.assertAlmostEqual(design.rate("switch",design.recipe("switch",lr_mult=.3),7_200_000),9e-6)

    def test_observation_normalization_preserves_nonproprioception(self):
        obs=np.arange(21,dtype=np.float32)
        scaled=normalized_obs(obs,(np.ones(17),np.full(17,4.)))
        np.testing.assert_array_equal(scaled[17:],obs[17:])
        np.testing.assert_array_equal(obs,np.arange(21,dtype="f"))
        np.testing.assert_allclose(scaled[:17],(obs[:17]-1)/2)

    def test_fixed_athlete_and_recipe_are_distinct(self):
        ref=[race(1,"earth",50),race(1,"to_moon",40)]
        strong=[race(1,"earth",50),race(1,"to_moon",48)]
        weak=[race(1,"earth",50),race(1,"to_moon",35)]
        a= comparison("switch",strong,ref)
        b= comparison("switch",weak,ref)
        self.assertTrue(a["passes"])
        case=design.initial_blocks()[0]
        info=[dict(method="uniform",recipe="norm",seed=i,**r) for i,r in enumerate((a,b,b))]
        self.assertEqual(queue.recipe_winners(case,info),[])
        self.assertFalse(comparison("switch",[race(1,"earth",30),strong[1]],ref)["passes"])
        with self.assertRaises(AssertionError):
            paired(strong,[dict(ref[0],physics="wrong"),ref[1]])

    def test_report_keeps_reference_label_and_numeric_score(self):
        from hpo.report import publish

        with TemporaryDirectory() as directory:
            root = Path(directory)
            athlete = root/"athletes"/"physics-main"
            save(root/"registration.json", {})
            save(athlete/"seal.json", dict(age=900000, participants=[dict(family="switch")]*2,
                                           labels=["candidate", "Switch"]))
            for i, metres in enumerate((48, 40)):
                save(athlete/f"independent-{i}.json",
                     dict(rows=[race(1,"earth",50),race(1,"to_moon",metres)], commands=0, seconds=0))
                row = race(1, "1-hard-2.0", metres)
                del row["time"]
                save(athlete/f"stress-{i}.json",dict(rows=[row],commands=0,seconds=0))
            campaign = SimpleNamespace(root=root, local=root, blocks=[], active={}, failed={},
                                       state=dict(admitted=[], nominations={}))
            publish(campaign, "main", {})
            with (root/"reports"/"main"/"fixed-athletes.csv").open() as report:
                rows = list(csv.DictReader(report))
            self.assertEqual({r["panel"] for r in rows}, {"independent", "stress"})
            for row in rows:
                self.assertEqual(row["reference_label"], "Switch")
                self.assertEqual(float(row["reference"]), 40.)

    def test_report_failure_is_contained_and_rate_limited(self):
        from hpo.runner import Campaign

        campaign = Campaign.__new__(Campaign)
        campaign.report_retry = {}
        with patch("hpo.report.publish", side_effect=TypeError("report bug")) as publish, \
             patch("hpo.runner.time", side_effect=[100, 101, 401]), \
             patch("hpo.runner.traceback.print_exc"):
            self.assertFalse(campaign.report("main", {}))
            self.assertFalse(campaign.report("main", {}))
            publish.side_effect = None
            self.assertTrue(campaign.report("main", {}))
        self.assertEqual(publish.call_count, 2)

    def test_independent_scoring_requires_exact_locked_participant(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)
            save(p/"seal.json",dict(participants=[]))
            save(p/"request.json",dict(family="running",cfg={},parent=None,weights="bad",sha="missing",
                 split="independent",seal=str(p/"seal.json")))
            with self.assertRaises(AssertionError):
                worker(p/"request.json",p/"empty.json")
