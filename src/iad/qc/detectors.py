"""Detectors behind the API.

``fake`` is a deterministic stand-in for tests. It does not look at MVTec
and must not be described as PatchCore. ``patchcore`` loads a memory bank
exported by ``scripts/export_checkpoint.py``.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Inspection:
    score: float
    heatmap: np.ndarray
    latency_ms: float


class FakeDetector:
    """Score is the mean red channel. Threshold is fixed at 0.5."""

    name = "fake"
    category = "fake"
    threshold = 0.5
    threshold_rule = "fixed 0.5 on mean red channel; test double only"
    ready = True

    def predict(self, rgb: np.ndarray) -> Inspection:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected an RGB image")
        score = float(image[:, :, 0].mean() / 255.0)
        heatmap = image[:, :, 0].astype(np.float32) / 255.0
        return Inspection(score=score, heatmap=heatmap, latency_ms=0.0)


class UnavailableDetector:
    name = "none"
    category = ""
    threshold = None
    threshold_rule = "no checkpoint loaded"
    ready = False

    def predict(self, rgb: np.ndarray) -> Inspection:
        raise RuntimeError(
            "No PatchCore checkpoint is loaded. Export one with "
            "scripts/export_checkpoint.py or set QC_DETECTOR=fake for tests."
        )


def heatmap_png(heatmap: np.ndarray) -> bytes:
    """Display scaling only. The API still returns the raw score separately."""
    values = np.asarray(heatmap, dtype=np.float64)
    lo = float(np.percentile(values, 1))
    hi = float(np.percentile(values, 99))
    if hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        scaled = np.zeros(values.shape, dtype=np.float64)
    else:
        scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    # Black -> purple -> orange. Enough to see a blob in the demo.
    red = np.clip(1.6 * scaled - 0.15, 0.0, 1.0)
    green = np.clip(1.4 * scaled - 0.55, 0.0, 1.0)
    blue = np.clip(0.55 * (1.0 - scaled) + 0.05, 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=-1)
    image = Image.fromarray((rgb * 255.0).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_detector():
    kind = os.environ.get("QC_DETECTOR", "auto").strip().lower()
    if kind == "fake":
        return FakeDetector()
    checkpoint = Path(os.environ.get("QC_CHECKPOINT", "checkpoints/published/toothbrush.npz"))
    if kind in {"auto", "patchcore"} and checkpoint.is_file():
        from iad.qc.patchcore_runtime import PatchCoreRuntime

        return PatchCoreRuntime(checkpoint)
    if kind == "patchcore":
        raise FileNotFoundError(f"PatchCore checkpoint not found: {checkpoint}")
    return UnavailableDetector()
