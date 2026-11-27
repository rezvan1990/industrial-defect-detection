"""Load an exported PatchCore bank and score one image.

Importing this module loads PyTorch. The API imports it only when a
checkpoint is actually used.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from iad.patchcore import PatchCore


class PatchCoreRuntime:
    def __init__(self, checkpoint: Path):
        blob = np.load(checkpoint, allow_pickle=False)
        meta = json.loads(blob["meta"].item())
        self.meta = meta
        self.name = "patchcore"
        self.category = str(meta["category"])
        self.threshold = float(meta["image_threshold"])
        self.threshold_rule = str(meta["threshold_rule"])
        self.ready = True
        self.image_size = int(meta["image_size"])
        self.model = PatchCore(
            layers=tuple(meta["layers"]),
            embed_dim=int(meta["embed_dim"]),
            coreset_ratio=float(meta["coreset_ratio"]),
            sampler=str(meta["sampler"]),
            neighborhood=int(meta["neighborhood"]),
            reweight_neighbors=int(meta["reweight_neighbors"]),
            proj_dim=128,
            gaussian_sigma=float(meta["gaussian_sigma"]),
            seed=int(meta["seed"]),
            batch_size=1,
            num_workers=0,
        )
        self.model.spatial = (int(meta["spatial"][0]), int(meta["spatial"][1]))
        self.model.memory = torch.from_numpy(np.array(blob["memory"], dtype=np.float32)).contiguous()

    def predict(self, rgb: np.ndarray):
        from iad.qc.detectors import Inspection

        image = Image.fromarray(np.asarray(rgb).astype(np.uint8)).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        t0 = time.perf_counter()
        scores, maps = self.model.score_images(tensor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Inspection(score=float(scores[0]), heatmap=maps[0], latency_ms=elapsed_ms)
