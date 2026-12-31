from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fixed_race import adaptive
from tier1.common import save


class AdaptiveTests(TestCase):
    def test_seed_allocation_and_optional_controls(self):
        parents={adaptive.HURDLE:{"name":adaptive.HURDLE},adaptive.RUNNER:{"name":adaptive.RUNNER}}
        rivals=[{"rival":str(i),"rival_sha":str(i),"menu":3} for i in range(3)]
        for name in adaptive.CATALOGUE:
            block=adaptive.record_jobs(Path("."),name,parents,rivals)
            for seed in adaptive.SEEDS:
                control,treatment=[job for _,job in block["jobs"] if job["seed"]==seed]
                self.assertEqual(control["parent"],treatment["parent"])
                self.assertEqual(control["family"],treatment["family"])
                if name=="prior-policy-kl":
                    self.assertEqual(control["teacher"],treatment["teacher"])
                    self.assertEqual(control["options"],[])
                    self.assertEqual(treatment["options"],["self-distill"])
                if name=="learned-layout-rival":
                    self.assertEqual(control["menu"],treatment["menu"])
                    self.assertEqual(treatment["options"],["rival"])

    def test_selector_advances_and_refuses_blocks_outside_resources(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            names=("prior-policy-kl","learned-layout-rival","warm-hpo")
            specs={name:dict(id=name,ages=[10,20],jobs=[("a",{})],family="wide",panel_slot=i)
                   for i,name in enumerate(names)}
            ready={name:(score,"early validation") for score,name in enumerate(names,1)}
            with patch.object(adaptive,"deficits",return_value=ready), \
                 patch.object(adaptive,"cost",return_value=2.), \
                 patch.object(adaptive,"resource_fit",return_value=True):
                self.assertEqual(adaptive.choose(root,{"candidates":specs},6,0)[1],"warm-hpo")
                save(root/"followups"/"warm-hpo"/"decision.json",{})
                self.assertEqual(adaptive.choose(root,{"candidates":specs},6,0)[1],"learned-layout-rival")
                with patch.object(adaptive,"resource_fit",return_value=False):
                    self.assertIsNone(adaptive.choose(root,{"candidates":specs},6,0))

    def test_development_evidence_unlocks_extensions_and_factorial(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            parents={adaptive.HURDLE:{"name":adaptive.HURDLE}}
            names=("competence-curriculum","terminal-pace")
            specs={name:dict(adaptive.record_jobs(root,name,parents,[]),panel_slot=i+1)
                   for i,name in enumerate(names)}
            for name,spec in specs.items():
                folder=root/"followups"/name
                save(folder/"decision.json",{})
                save(folder/f'independent-{spec["ages"][-1]}.json',
                     dict(paired_seeds=[dict(finish_change=.9,pace_change=.9)]*3))
            with patch.object(adaptive,"deficits",return_value={}), \
                 patch.object(adaptive,"cost",return_value=2.), \
                 patch.object(adaptive,"resource_fit",return_value=True):
                self.assertIsNone(adaptive.choose(root,{"candidates":specs},12,0))
                for name,spec in specs.items():
                    folder=root/"followups"/name
                    save(folder/f'dev-{spec["ages"][0]}.json',
                         dict(paired_seeds=[dict(finish_change=.02,pace_change=.02)]*3))
                    save(folder/f'dev-{spec["ages"][-1]}.json',
                         dict(paired_seeds=[dict(finish_change=.07,pace_change=.05)]*3))
                _,key,_,extension=adaptive.choose(root,{"candidates":specs},12,0)
                self.assertTrue(key.endswith("-extend"))
                self.assertEqual(extension["inherited"],specs[extension["origin"]]["ages"][-1])
                for name in names:
                    save(root/"followups"/f"{name}-extend"/"decision.json",{})
                _,key,_,combination=adaptive.choose(root,{"candidates":specs},12,0)
                self.assertEqual(key,"curriculum-pace-combination")
                self.assertEqual(len(combination["jobs"]),12)
