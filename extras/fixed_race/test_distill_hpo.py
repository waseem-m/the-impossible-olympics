from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fixed_race import distill_hpo as h
from tier1.common import save


class DistillTests(TestCase):
    def test_ranked_followup_preserves_admitted_then_archives_then_long_matched(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            profiles={key:None for key in ("wide","spring-running",*h.FRONTIER)}
            save(root/h.FOLLOWUP/"registration.json",{})
            active=h.block("preexisting","wide",[],(h.BASE,))
            save(root/"blocks/preexisting/decision.json",active)
            self.assertEqual(h.next_block(root,profiles)["name"],"preexisting")
            save(root/"blocks/preexisting/done.json",dict(state="complete"))
            for expected in h.followup_blocks():
                proposed=h.next_block(root,profiles)
                self.assertEqual(proposed,expected)
                self.finish(root,expected)
            living=h.followup_blocks()[2]
            self.assertEqual(living["seeds"],h.FRESH)
            self.assertEqual(living["ages"],(9_437_184,12_582_912))
            self.assertEqual(living["minimum_resume"],h.LONG)

    @staticmethod
    def finish(root,b):
        out=root/"blocks"/b["name"]
        save(out/"decision.json",b)
        save(out/"done.json",{"state":"complete"})
        return out

    def test_frontier_grids_and_both_rate_fallbacks(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            profiles={k:h.Profile(k,{},("biped","hurdles"),(h.MID,h.BASE,h.LONG,h.DEEP))
                      for k in ("wide",*h.FRONTIER)}
            wide=h.next_block(root,profiles)
            pending=root/"blocks"/"wide-confirm"
            confirm=h.block("wide-confirm","wide",[("control",0.,1.,None)],(h.BASE,),confirm=True)
            save(pending/"decision.json",confirm)
            self.finish(root,wide)
            self.assertEqual(h.next_block(root,profiles)["name"],"wide-confirm")
            save(pending/"done.json",{"state":"complete"})
            for key in h.FRONTIER:
                grid=h.next_block(root,profiles)
                self.assertEqual(grid["profile"],key)
                self.assertEqual([a[1] for a in grid["arms"]],list(h.FRONTIER_GRID))
                self.finish(root,grid)
            for key in h.FRONTIER:
                rate=h.next_block(root,profiles)
                self.assertEqual(rate["profile"],key)
                self.assertTrue(rate["name"].endswith("rate-first"))
                self.assertEqual([(a[1],a[2]) for a in rate["arms"]],[(0.,h.FRONTIER[key][-1]),(.125,h.FRONTIER[key][-1])])
                self.finish(root,rate)

    def test_frontier_deep_rung_uses_both_length_receipts(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            key="living-randomized"
            profile=h.Profile(key,{},("biped","hurdles"),(h.MID,h.BASE,h.LONG,h.DEEP))
            grid=h.block(f"{key}-frontier-grid",key,[("control",0.,1.,None)],(h.MID,h.BASE))
            long=h.block(f"{key}-long-example",key,[("control",0.,1.,None),("kl",.125,1.,None)],(h.LONG,))
            out=self.finish(root,long)
            ordinary={"parent":{"pace":3.},**{f"{seed}:kl":{"parent":dict(joint=25,finish_change=.04,pace_change=.03)}
                                              for seed in h.SEEDS}}
            receipt=dict(tiers={"ordinary":ordinary})
            save(out/str(h.LONG)/"dev-1.json",receipt)
            finished={b["name"]:b for b in (grid,long)}
            self.assertFalse(any(b["ages"]== (h.DEEP,) for _,b in h.frontier_choices(root,finished,{key:profile})))
            save(out/str(h.LONG)/"dev-2.json",receipt)
            self.assertTrue(any(b["ages"]== (h.DEEP,) for _,b in h.frontier_choices(root,finished,{key:profile})))

    def test_checkpoint_receipt_filename_works_on_shared_storage(self):
        self.assertEqual(h.receipt_name("208041:control-3145728"),"208041--control-3145728")
        self.assertEqual(h.receipt_name("ref-Spring"),"ref-Spring")

    def test_reporting_with_incremental_receipts(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            save(root/"registration.json",{})
            h.report(root)
            self.assertIn("Training blocks",(root/"LATEST.md").read_text())
            screen=root/"archive-comparison/independent-1.json"
            save(screen,dict(tiers={"ordinary":{"some athlete":dict(
                finishes=2,n=3,pace=2.,parent=dict(strict_pair=False,practical_pair=False,joint=2))}}))
            h.report(root)
            self.assertIn("2/3 legal finishes",(root/"LATEST.md").read_text())

    def test_separate_panels_and_matched_length_keys(self):
        primary=h.scenarios("independent","confirm-wide",1)
        extended=h.scenarios("independent","confirm-wide",2)
        self.assertEqual([(r["key"],r["tier"]) for r in primary],
                         [(r["key"],r["tier"]) for r in extended])
        for phase in ("dev","validation"):
            self.assertFalse({r["key"] for r in primary} & {r["key"] for r in h.scenarios(phase,"confirm-wide",1)})

    def test_grid_and_multiple_transfer_parents(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            profiles={"wide":h.Profile("wide",{},("biped","hurdles"),(h.MID,h.BASE,h.LONG)),
                      "runner":h.Profile("runner",{},("biped","running"),(900000,1800000,3600000)),
                      "second":h.Profile("second",{},("biped","hurdles"),(h.MID,h.BASE,h.LONG))}
            grid=h.next_block(p,profiles)
            self.assertEqual(sorted(a[1] for a in grid["arms"]),list(h.GRID))
            def finish(b):
                out=p/"blocks"/b["name"]
                save(out/"decision.json",b)
                save(out/"done.json",{"state":"complete"})
            finish(grid)
            runner=h.next_block(p,profiles)
            self.assertEqual(runner["profile"],"runner")
            finish(runner)
            self.assertEqual(h.next_block(p,profiles)["profile"],"second")

    def test_confirmatory_results_do_not_unlock_more_training(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            profiles={"wide":h.Profile("wide",{},("biped","hurdles"),(h.MID,h.BASE,h.LONG))}
            grid=h.next_block(p,profiles)
            out=p/"blocks"/grid["name"]
            save(out/"decision.json",grid)
            save(out/"done.json",{"state":"complete"})
            save(out/str(h.BASE)/"independent-1.json",{"tiers":{}})
            self.assertIsNone(h.next_block(p,profiles))
