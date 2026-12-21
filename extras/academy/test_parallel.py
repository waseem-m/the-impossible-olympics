"""Keep the offline batch audit independent of CUDA and simulator scoring."""

from unittest import TestCase
from unittest.mock import patch

import torch

from academy.parallel import ATOL, CHUNK, compare, group_policy, cpu_policy, host


class Groups(TestCase):
    def test_asymmetric_and_partial(self):
        # A different non-square last layer in each group and one leftover actor.
        g = torch.Generator().manual_seed(1178)
        shapes = ((9, 7), (9,), (9, 9), (9,), (6, 9), (6,))
        layers = [torch.randn(CHUNK + 1, *shape, generator=g) * 0.25 for shape in shapes]
        states = torch.randn(11, 7, generator=g)
        reference = torch.full((CHUNK + 1, 11, 6), float("nan"))
        cpu_policy(layers, states, reference)
        with patch("torch.cuda.is_available", side_effect=AssertionError("CPU mode queried CUDA")):
            actual = host(layers, states, reference)
        self.assertEqual(actual["above_tolerance"], 0)
        self.assertLess(actual["max_abs"], ATOL)
        # Misrouted outputs would keep their shape while changing the answers.
        swapped = group_policy(layers, states).roll(1, dims=0)
        self.assertGreater(compare(swapped, reference)["above_tolerance"], 0)

    def test_bad_numbers_and_threshold(self):
        x = torch.tensor([0.0, 0.0, 0.0])
        self.assertEqual(compare(x, torch.tensor([0.0, ATOL / 2, 2 * ATOL]))["above_tolerance"], 1)
        with self.assertRaises(AssertionError):
            compare(x, torch.tensor([0.0, float("nan"), 0.0]))
