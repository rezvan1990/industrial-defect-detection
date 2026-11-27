#!/usr/bin/env python3
"""Fit PatchCore on one category and write a memory-bank checkpoint.

The backbone weights are not stored. The file holds the coreset, the
training-image 99th-percentile score, and the settings needed to score
a new image with the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iad.data import MVTecDataset
from iad.patchcore import PatchCore
from iad.seed import set_seed


def export(category: str, config_path: Path, output: Path) -> dict:
    with config_path.open() as handle:
        cfg = yaml.safe_load(handle)
    seed = int(cfg["seed"])
    set_seed(seed)
    pc = cfg["patchcore"]
    train = MVTecDataset(cfg["data_root"], category, "train", int(cfg["image_size"]))
    model = PatchCore(
        layers=tuple(pc["layers"]),
        embed_dim=int(pc["embed_dim"]),
        coreset_ratio=float(pc["coreset_ratio"]),
        sampler=pc["sampler"],
        neighborhood=int(pc["neighborhood"]),
        reweight_neighbors=int(pc["reweight_neighbors"]),
        proj_dim=int(pc["proj_dim"]),
        gaussian_sigma=float(pc["gaussian_sigma"]),
        seed=seed,
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
    )
    info = model.fit(train, keep_features=False)
    train_scores = model.predict(train).image_scores
    threshold = float(np.percentile(train_scores, 99))
    meta = {
        "category": category,
        "seed": seed,
        "image_size": int(cfg["image_size"]),
        "layers": list(pc["layers"]),
        "embed_dim": int(pc["embed_dim"]),
        "coreset_ratio": float(pc["coreset_ratio"]),
        "sampler": pc["sampler"],
        "neighborhood": int(pc["neighborhood"]),
        "reweight_neighbors": int(pc["reweight_neighbors"]),
        "gaussian_sigma": float(pc["gaussian_sigma"]),
        "spatial": info["spatial"],
        "n_memory": int(model.memory.shape[0]),
        "embed_width": int(model.memory.shape[1]),
        "image_threshold": threshold,
        "threshold_rule": "99th percentile of training image scores",
        "n_train": len(train),
        "train_image_score_min": float(train_scores.min()),
        "train_image_score_max": float(train_scores.max()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        memory=model.memory.numpy().astype(np.float32),
        meta=np.array(json.dumps(meta)),
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a PatchCore memory bank")
    parser.add_argument("--category", default="toothbrush")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--output",
        default=str(ROOT / "checkpoints" / "published" / "toothbrush.npz"),
    )
    args = parser.parse_args()
    meta = export(args.category, Path(args.config), Path(args.output))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
