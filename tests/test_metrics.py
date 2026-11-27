"""Sanity checks for AUROC, PRO, and F1. No dataset and no backbone."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iad.metrics import best_image_f1, best_pixel_f1, image_auroc, image_f1_at, pixel_auroc, pro_auc


class MetricsTest(unittest.TestCase):
    def test_image_auroc_perfect_and_reversed(self):
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(image_auroc(labels, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(image_auroc(labels, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_pixel_auroc_perfect(self):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[0, 0] = 1
        amap = np.zeros((4, 4), dtype=np.float32)
        amap[0, 0] = 1
        self.assertAlmostEqual(pixel_auroc([mask], [amap]), 1.0)

    def test_pro_perfect_separation(self):
        mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        amap = np.array([[1.0, 0.0], [0.0, 0.0]])
        score = pro_auc([mask], [amap])
        self.assertIsNotNone(score)
        self.assertGreater(score, 0.95)

    def test_pro_inverted_is_low(self):
        mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        amap = np.array([[0.0, 1.0], [1.0, 1.0]])
        score = pro_auc([mask], [amap])
        self.assertIsNotNone(score)
        self.assertLess(score, 0.05)

    def test_pro_constant_map_is_not_perfect(self):
        mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        amap = np.ones((2, 2))
        score = pro_auc([mask], [amap])
        self.assertIsNotNone(score)
        self.assertGreater(score, 0.05)
        self.assertLess(score, 0.25)

    def test_image_f1_oracle_finds_a_perfect_cut(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        best = best_image_f1(labels, scores)
        self.assertAlmostEqual(best["f1"], 1.0)
        at = image_f1_at(labels, scores, 0.8)
        self.assertAlmostEqual(at["f1"], 1.0)

    def test_pixel_f1_oracle(self):
        mask = np.zeros((2, 2), dtype=np.uint8)
        mask[0, 0] = 1
        amap = np.array([[0.9, 0.1], [0.2, 0.0]])
        best = best_pixel_f1([mask], [amap])
        self.assertAlmostEqual(best["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
