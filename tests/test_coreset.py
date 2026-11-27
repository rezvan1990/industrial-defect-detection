"""Coreset selection and the image-score reweight, without the backbone."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iad.patchcore import greedy_coreset_indices, random_indices, reweighted_image_scores


class CoresetTest(unittest.TestCase):
    def test_coreset_size_and_uniqueness(self):
        features = torch.randn(40, 16)
        idx = greedy_coreset_indices(features, n_select=7, proj_dim=8, seed=42)
        self.assertEqual(idx.shape, (7,))
        self.assertEqual(len(set(idx.tolist())), 7)
        self.assertTrue(np.all(idx >= 0))
        self.assertTrue(np.all(idx < 40))

    def test_coreset_covers_a_distant_point(self):
        near = torch.zeros(20, 4)
        near[:, 0] = torch.linspace(0, 0.05, 20)
        far = torch.zeros(1, 4)
        far[0, 0] = 10.0
        features = torch.cat([near, far], dim=0)
        idx = greedy_coreset_indices(features, n_select=2, proj_dim=4, seed=0)
        self.assertIn(20, set(idx.tolist()))

    def test_random_indices_are_sorted_and_seeded(self):
        a = random_indices(30, 5, seed=1)
        b = random_indices(30, 5, seed=1)
        c = random_indices(30, 5, seed=2)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(np.all(np.diff(a) > 0))

    def test_reweight_matches_softmax_formula(self):
        # One image, two patches. The second patch is worse.
        patch_scores = torch.tensor([[[0.2, 1.0]]])  # will be reshaped as (B, H, W) = (1, 1, 2)
        # Wait, shape (1, 1, 2) is H=1, W=2. Good.
        nn_index = torch.zeros(1, 1, 2, dtype=torch.long)
        features = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]])  # (1, 1, 2, 2)
        memory = torch.tensor(
            [
                [0.0, 0.0],
                [8.0, 0.0],
                [0.0, 8.0],
            ],
            dtype=torch.float32,
        )
        # Nearest of the bad patch: patch feature [1, 0] is closest to memory[0] = [0, 0], dist 1.
        # But nn_index says 0 for both. The function trusts nn_index.
        # Support of memory[0] with k=3 is all three, sorted by distance from memory[0].
        score = reweighted_image_scores(patch_scores, nn_index, features, memory, neighbors=3)
        query = torch.tensor([[1.0, 0.0]])
        support = memory  # all of them; order is by distance from memory[0]
        # distances from memory[0]: 0, 8, 8 so order is 0, 1, 2 or 0, 2, 1. topk is stable-ish.
        d_mem = torch.cdist(memory[:1], memory)
        order = torch.topk(d_mem, k=3, largest=False).indices[0]
        dist = torch.linalg.norm(query - memory[order], dim=1)
        weight = (1.0 - torch.softmax(dist, dim=0))[0]
        expected = weight * 1.0
        self.assertAlmostEqual(float(score), float(expected), places=5)

    def test_reweight_single_neighbor_is_the_max(self):
        patch_scores = torch.tensor([[[0.2, 0.7, 0.1]]])
        nn_index = torch.zeros(1, 1, 3, dtype=torch.long)
        features = torch.zeros(1, 1, 3, 2)
        memory = torch.zeros(1, 2)
        score = reweighted_image_scores(patch_scores, nn_index, features, memory, neighbors=1)
        self.assertAlmostEqual(float(score), 0.7, places=6)


if __name__ == "__main__":
    unittest.main()
