#!/usr/bin/env python3
"""Build assets/comparison.png and results/summary.json from per-category results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iad.visualize import save_comparison

METRICS = ("image_auroc", "pixel_auroc", "pro")


def _load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def main() -> None:
    results_dir = ROOT / "results"
    files = sorted(p for p in results_dir.glob("*.json") if not p.name.startswith(("ablation_", "environment", "summary")))
    if not files:
        raise SystemExit(f"no category results in {results_dir}")
    rows = []
    summary = []
    for path in files:
        payload = _load(path)
        category = payload["category"]
        for method in ("patchcore", "autoencoder"):
            block = payload.get(method)
            if not block:
                continue
            row = {
                "category": category,
                "method": method,
                "image_auroc": block.get("image_auroc"),
                "pixel_auroc": block.get("pixel_auroc"),
                "pro": block.get("pro"),
                "ms_per_image": block.get("ms_per_image"),
                "n_train": payload.get("n_train"),
                "n_test": payload.get("n_test"),
            }
            rows.append(row)
            summary.append(row)
    # Stable MVTec order from the config when possible.
    order = []
    config_path = ROOT / "configs" / "default.yaml"
    if config_path.exists():
        import yaml

        with config_path.open() as handle:
            order = yaml.safe_load(handle).get("categories") or []
    rank = {name: i for i, name in enumerate(order)}
    rows.sort(key=lambda r: (rank.get(r["category"], 999), r["method"]))
    summary.sort(key=lambda r: (rank.get(r["category"], 999), r["method"]))
    save_comparison(ROOT / "assets" / "comparison.png", rows)
    means = {}
    for method in ("patchcore", "autoencoder"):
        group = [r for r in summary if r["method"] == method]
        means[method] = {
            key: _mean([r[key] for r in group])
            for key in METRICS
        }
        means[method]["n_categories"] = len(group)
    out = {"rows": summary, "mean": means}
    (results_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    _print_table(summary, means)
    print(f"wrote {ROOT / 'assets' / 'comparison.png'}")


def _mean(values) -> float | None:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def _print_table(summary: list[dict], means: dict) -> None:
    print(f"{'category':<14} {'method':<12} {'image':>8} {'pixel':>8} {'pro':>8} {'ms':>8}")
    for row in summary:
        print(
            f"{row['category']:<14} {row['method']:<12} "
            f"{_fmt(row['image_auroc']):>8} {_fmt(row['pixel_auroc']):>8} "
            f"{_fmt(row['pro']):>8} {_fmt(row['ms_per_image'], 1):>8}"
        )
    for method, stats in means.items():
        print(
            f"{'mean':<14} {method:<12} "
            f"{_fmt(stats['image_auroc']):>8} {_fmt(stats['pixel_auroc']):>8} "
            f"{_fmt(stats['pro']):>8}"
        )


def _fmt(value, digits=3) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    main()
