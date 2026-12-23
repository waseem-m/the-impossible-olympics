"""Small publication and analysis tests, using synthetic scores only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from . import analysis as a, courses as c, summaries, statistics
from .files import SLOT, data, table
from .review import validate


class Selection(TestCase):
    def test_inherited(self):
        rows = [
            dict(
                group="spring",
                method="career",
                run="demo",
                searchable="1",
                mark=str(k),
                decisions=str(k * SLOT),
                parent="0",
                additional=str(k * SLOT),
                actor="f" + str(k),
            )
            for k in (*c.GRID, *c.EXTRA)
        ]
        fixed, menus = summaries.grid(rows)
        self.assertEqual([len(x) for x in menus.values()], [9, 17, 25])
        self.assertEqual(fixed["matched"][0]["mark"], "384")
        self.assertEqual(fixed["early"][0]["mark"], "424")
        self.assertEqual(fixed["last"][0]["mark"], "488")
        with self.assertRaises(AssertionError):
            summaries.grid(rows[1:])

    def test_public_reselection(self):
        rows = [
            dict(
                group="controls",
                method="test",
                run="mock",
                searchable="1",
                mark=str(k),
                decisions=str(1000 + k * SLOT),
                parent="1000",
                additional=str(k * SLOT),
                actor="f" + str(k),
            )
            for k in (0, 1)
        ]
        roles = [dict(rows[ix], role=role) for ix, role in ((0, "parent"), (0, "best"), (1, "last"))]
        curve = [
            dict(
                run="mock",
                series="best",
                chances=2,
                val_starts=24,
                selected=1000,
                selected_passes=24,
                endpoint_passes=24,
                start=1000,
                stop=1000 + SLOT,
                area="",
                chord=1.0,
            )
        ]
        scores = [
            dict(
                actor=row["actor"],
                panel=n,
                key=k,
                draw=-1,
                success=1,
                status="pass",
                finish=7,
                stop=7,
                strict=1,
                prefix=3,
                fall=-1,
                hit=-1,
                solver_stop=7,
                early_ticks=0,
            )
            for row in rows
            for n, k in c.trials("validation")
        ]
        with TemporaryDirectory() as d:
            table(Path(d) / "validation.csv.gz", scores)
            self.assertEqual(validate(Path(d), rows, roles, curve)["f1"], (12, 12))
            with self.assertRaises(AssertionError):
                validate(Path(d), rows, [roles[0], dict(rows[-1], role="best"), roles[-1]], curve)

    def test_generalization_clusters(self):
        rows = []
        obs = {}
        for root in (6201, 6202, 6203, 6204, 6205, 6206):
            for mode in ("ppd", "copy", "anchor", "ppo", "early", "late"):
                n = 1 if mode in ("early", "late") else 4
                for rep in range(n):
                    uid = f"{root}-{mode}-{rep}"
                    x = np.zeros((1, 3, 96, len(a.IX)))
                    passed = (mode == "early") or (mode == "ppd" and root == 6202)
                    x[..., 0] = int(passed)
                    x[..., 3] = int(passed) * 2000
                    x[..., a.IX["timeout"]] = int(not passed)
                    obs[uid] = x
                    rows.append(
                        dict(
                            group="repeat",
                            method=mode,
                            role="last",
                            actor=uid,
                            seed=root * 10 + rep,
                            root=f"specialist-{root}",
                            mark="1",
                            decisions="123",
                            run=uid,
                        )
                    )

        def plain(x, tag):
            return (float(x.mean()),) * 3

        with TemporaryDirectory() as d, mock.patch.object(statistics, "crossed", plain):
            a.boards(rows, obs, Path(d))
            a.recovery(rows, obs, Path(d))
            r = next(
                v for v in data(Path(d) / "board.csv") if v["method"] == "ppd" and v["panel"] == "mean"
            )
            self.assertEqual((r["units"], r["rate"]), ("6", "0.166667"))
            r = next(
                v
                for v in data(Path(d) / "recovery.csv")
                if v["method"] == "ppd" and v["panel"] == "mean" and v["bucket"] == "lost"
            )
            self.assertEqual((int(r["eligible"]), int(r["passed"])), (6 * 4 * 288, 4 * 288))

    def test_timing_and_failures(self):
        left = np.array([20, 0, 10, 0, 20, 13])
        right = np.array([0, 10, 20, 0, 20, 12])
        self.assertEqual(statistics.duel(left, right).tolist(), [1, -1, 1, 0, 0, -1])
        self.assertTrue(np.all(statistics.duel(left, right) == -statistics.duel(right, left)))
        ob = np.zeros((6, len(a.IX)))
        ob[:, 0] = left > 0
        ob[:, 3] = left
        self.assertEqual(a.stats(ob)["legal_s"], 0.0315)
        self.assertEqual(a.stats(ob)["passes"], 4)
