#!/usr/bin/env python3
"""Evaluate every category in the config, then draw the comparison figure.

Ablations (backbone layers, coreset ratio, random memory) run on the
categories listed under ``ablation_categories``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _already_done(category: str, needs_ablation: bool) -> bool:
    path = ROOT / "results" / f"{category}.json"
    if not path.is_file():
        return False
    with path.open() as handle:
        payload = json.load(handle)
    if "patchcore" not in payload or "autoencoder" not in payload:
        return False
    # image_auroc_mean is written by the final autoencoder scoring.
    if "image_auroc_mean" not in payload["autoencoder"]:
        return False
    if needs_ablation and not (ROOT / "results" / f"ablation_{category}.json").is_file():
        return False
    return True


def main() -> None:
    with (ROOT / "configs" / "default.yaml").open() as handle:
        cfg = yaml.safe_load(handle)
    ablate = set(cfg.get("ablation_categories") or [])
    python = sys.executable
    for category in cfg["categories"]:
        needs_ablation = category in ablate
        if _already_done(category, needs_ablation):
            print(f"==> skip {category} (results already present)", flush=True)
            continue
        command = [python, str(ROOT / "run.py"), "--category", category]
        if needs_ablation:
            command.append("--ablation")
        print("==>", " ".join(command), flush=True)
        subprocess.check_call(command, cwd=ROOT)
    subprocess.check_call([python, str(ROOT / "scripts" / "plot_summary.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
