"""Concurrency may change the clock, never the experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from academy import early


class Early(unittest.TestCase):
    def test_rejects_wrong_seeds_and_partial_transfers(self):
        for seeds in ([], [3301, 3301], [3201], [3317]):
            with self.assertRaises(ValueError):
                early.plan(seeds)
        with TemporaryDirectory() as td, patch("academy.transfer.OUT", Path(td)):
            folder = Path(td) / "transfer" / "stand" / "direct-3302"
            folder.mkdir(parents=True)
            for completed in [False, True]:
                if completed:
                    (folder / "complete.json").touch()
                with self.assertRaises(FileExistsError):
                    early.plan([3301, 3302])

    def test_blocks_without_exams_and_only_after_training(self):
        with (
            TemporaryDirectory() as td,
            patch("academy.transfer.OUT", Path(td)),
            patch("academy.early.OUT", Path(td)),
        ):
            with self.assertRaisesRegex(RuntimeError, "complete block"):
                early.run([3301], 1)
            self.assertFalse((Path(td) / "transfer").exists())
            with self.assertRaises(ValueError):
                early.run([3301], 0)
            jobs = early.plan([3301, 3302])
            self.assertEqual(early.plan([3301]) + early.plan([3302]), jobs)
            for seed in (3301, 3302):
                common = ("confirm", "transfer", 384, 0.00022)
                expected = [
                    (*common, "race", seed, a, False) for a in ("fresh", "ramp", "academy", "no-up")
                ]
                expected.extend(
                    (*common, "stand", seed, a, False) for a in ("fresh", "direct", "academy")
                )
                self.assertEqual([j for j in jobs if j[5] == seed], expected)
