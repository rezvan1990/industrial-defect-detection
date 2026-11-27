"""MVTec AD loader.

The archive layout is the official one: ``<category>/train/good``,
``<category>/test/<defect>``, and ``<category>/ground_truth/<defect>``.
Images are resized to a square. Masks use nearest-neighbour so a pixel
stays either defect or background.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MVTEC_CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_category_dir(path: Path) -> bool:
    return path.is_dir() and (path / "train" / "good").is_dir()


def resolve_root(root: str | Path) -> Path:
    """Find the directory that directly contains category folders."""
    root = Path(root)
    candidates = [root, root / "mvtec_anomaly_detection", root / "mvtec"]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        if any(_is_category_dir(child) for child in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(
        f"No MVTec AD categories under {root}. "
        "Download them with: python scripts/download_mvtec.py"
    )


def available_categories(root: str | Path) -> list[str]:
    dataset_root = resolve_root(root)
    names = [p.name for p in sorted(dataset_root.iterdir()) if _is_category_dir(p)]
    return names


def _mask_path(category_dir: Path, defect: str, stem: str) -> Path:
    ground_truth = category_dir / "ground_truth" / defect
    for candidate in (
        ground_truth / f"{stem}_mask.png",
        ground_truth / f"{stem}.png",
        ground_truth / f"{stem}_mask.jpg",
    ):
        if candidate.is_file():
            return candidate
    if ground_truth.is_dir():
        matches = sorted(p for p in ground_truth.glob(stem + "*") if p.is_file())
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No ground-truth mask for {defect}/{stem} in {category_dir}")


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str, image_size: int = 224):
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        self.root = resolve_root(root)
        self.category = category
        self.split = split
        self.image_size = int(image_size)
        category_dir = self.root / category
        if not _is_category_dir(category_dir):
            known = ", ".join(available_categories(self.root)) or "(none)"
            raise FileNotFoundError(
                f"Category {category!r} is not in {self.root}. Available: {known}"
            )
        self.samples: list[tuple[Path, Path | None, int, str]] = []
        split_dir = category_dir / split
        defect_dirs = [p for p in sorted(split_dir.iterdir()) if p.is_dir()]
        for defect_dir in defect_dirs:
            defect = defect_dir.name
            label = 0 if defect == "good" else 1
            for image_path in sorted(defect_dir.iterdir()):
                if image_path.suffix.lower() not in _IMAGE_EXTS:
                    continue
                mask = None
                if label == 1:
                    mask = _mask_path(category_dir, defect, image_path.stem)
                self.samples.append((image_path, mask, label, defect))
        if not self.samples:
            raise FileNotFoundError(f"No images in {split_dir}")
        if split == "train" and any(label == 1 for _, _, label, _ in self.samples):
            raise RuntimeError(f"{category} train split contains a defective image")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        path, mask_path, label, defect = self.samples[index]
        image = _load_rgb(path, self.image_size)
        if mask_path is None:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        else:
            mask = _load_mask(mask_path, self.image_size)
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "label": label,
            "defect": defect,
            "path": f"{defect}/{path.name}",
        }


def _load_rgb(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    # CHW, values in [0, 1]. Both models consume this; PatchCore normalizes further.
    return np.transpose(array, (2, 0, 1))


def _load_mask(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as handle:
        mask = handle.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        array = np.asarray(mask)
    return (array > 0).astype(np.uint8)
