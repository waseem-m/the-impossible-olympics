from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fixed_race import distill_hpo as h
from tier1.common import save


class DistillTests(TestCase):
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
