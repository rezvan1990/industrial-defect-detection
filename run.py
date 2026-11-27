#!/usr/bin/env python3
"""Train and evaluate one MVTec AD category.

Examples
--------
python run.py --category bottle
python run.py --category carpet --ablation
python run.py --category toothbrush --methods patchcore
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Thread pools must be set before torch is imported.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import yaml

from iad.experiment import environment_info, run_category


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsupervised anomaly detection on one MVTec category")
    parser.add_argument("--category", required=True, help="MVTec category, for example bottle")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--methods", nargs="+", default=["patchcore", "ae"], choices=["patchcore", "ae"])
    parser.add_argument("--ablation", action="store_true", help="Also run layer and coreset ablations")
    parser.add_argument("--epochs", type=int, default=None, help="Override autoencoder epochs")
    parser.add_argument("--coreset-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--assets-dir", default=str(ROOT / "assets"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    if args.epochs is not None:
        cfg["autoencoder"]["epochs"] = args.epochs
    if args.coreset_ratio is not None:
        cfg["patchcore"]["coreset_ratio"] = args.coreset_ratio
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.data_root is not None:
        cfg["data_root"] = args.data_root
    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    import json

    (results_dir / "environment.json").write_text(json.dumps(environment_info(cfg), indent=2) + "\n")
    run_category(
        category=args.category,
        cfg=cfg,
        methods=list(args.methods),
        ablation=bool(args.ablation),
        results_dir=results_dir,
        assets_dir=assets_dir,
    )


if __name__ == "__main__":
    main()
