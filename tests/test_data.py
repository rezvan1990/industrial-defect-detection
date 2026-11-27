"""Loader checks on a tiny fake category. Does not touch the real dataset."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iad.data import MVTecDataset, available_categories


def _write_rgb(path: Path, color: tuple[int, int, int], size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color).save(path)


def _write_mask(path: Path, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[4:12, 8:20] = 255
    Image.fromarray(mask, mode="L").save(path)


class DataTest(unittest.TestCase):
    def test_train_and_test_shapes_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "toy"
            _write_rgb(cat / "train" / "good" / "000.png", (10, 20, 30))
            _write_rgb(cat / "train" / "good" / "001.png", (12, 20, 30))
            _write_rgb(cat / "test" / "good" / "000.png", (10, 20, 30))
            _write_rgb(cat / "test" / "scratch" / "003.png", (200, 10, 10))
            _write_mask(cat / "ground_truth" / "scratch" / "003_mask.png")
            self.assertEqual(available_categories(root), ["toy"])
            train = MVTecDataset(root, "toy", "train", image_size=16)
            test = MVTecDataset(root, "toy", "test", image_size=16)
            self.assertEqual(len(train), 2)
            self.assertEqual(len(test), 2)
            good = test[0]
            bad = test[1]
            self.assertEqual(good["label"], 0)
            self.assertEqual(int(good["mask"].sum()), 0)
            self.assertEqual(bad["label"], 1)
            self.assertGreater(int(bad["mask"].sum()), 0)
            self.assertEqual(tuple(bad["image"].shape), (3, 16, 16))
            self.assertEqual(bad["defect"], "scratch")
            self.assertTrue(bad["path"].endswith("003.png"))


if __name__ == "__main__":
    unittest.main()
