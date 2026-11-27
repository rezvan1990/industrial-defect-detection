"""Figures for the README. Display scaling is per map and is not used in metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PATCHCORE = "#1f4e79"
_AE = "#e07a3d"


def _display_map(anomaly_map: np.ndarray) -> np.ndarray:
    values = np.asarray(anomaly_map, dtype=np.float64)
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    if hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def select_examples(defects: list[str], labels: np.ndarray, limit: int = 3) -> list[int]:
    """One image from each defect type, up to ``limit``. Falls back to a spread."""
    anomalous = [i for i, label in enumerate(labels) if int(label) == 1]
    by_defect: dict[str, list[int]] = {}
    for index in anomalous:
        by_defect.setdefault(defects[index], []).append(index)
    chosen: list[int] = []
    if len(by_defect) >= 2:
        for defect in sorted(by_defect):
            group = by_defect[defect]
            chosen.append(group[len(group) // 2])
            if len(chosen) >= limit:
                break
        return chosen
    if not anomalous:
        return []
    if len(anomalous) <= limit:
        return anomalous
    picks = np.linspace(0, len(anomalous) - 1, limit).astype(int)
    return [anomalous[int(i)] for i in picks]


def save_qualitative(
    path: str | Path,
    category: str,
    images: np.ndarray,
    masks: np.ndarray,
    indices: list[int],
    defects: list[str],
    patchcore_maps: np.ndarray | None = None,
    ae_maps: np.ndarray | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[tuple[str, str]] = [("input", "Image"), ("mask", "Ground truth")]
    if patchcore_maps is not None:
        columns.append(("patchcore", "PatchCore"))
    if ae_maps is not None:
        columns.append(("ae", "Autoencoder"))
    n_rows = len(indices)
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.45 * n_rows), squeeze=False)
    for row, index in enumerate(indices):
        for col, (kind, title) in enumerate(columns):
            ax = axes[row, col]
            if kind == "input":
                ax.imshow(images[index])
            elif kind == "mask":
                ax.imshow(masks[index], cmap="gray", vmin=0, vmax=1)
            elif kind == "patchcore":
                ax.imshow(_display_map(patchcore_maps[index]), cmap="magma", vmin=0, vmax=1)
            else:
                ax.imshow(_display_map(ae_maps[index]), cmap="magma", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=11)
            if col == 0:
                ax.set_ylabel(defects[index].replace("_", " "), fontsize=10)
    fig.suptitle(category.replace("_", " "), fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_comparison(path: str | Path, rows: list[dict]) -> None:
    """Grouped bars: one panel each for image AUROC, pixel AUROC, and PRO."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    categories = []
    for row in rows:
        if row["category"] not in categories:
            categories.append(row["category"])
    metrics = [
        ("image_auroc", "Image AUROC"),
        ("pixel_auroc", "Pixel AUROC"),
        ("pro", "PRO"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 0.38 * len(categories) + 1.6), sharey=True)
    y = np.arange(len(categories))
    height = 0.38
    for ax, (key, title) in zip(axes, metrics):
        pc = [_lookup(rows, cat, "patchcore", key) for cat in categories]
        ae = [_lookup(rows, cat, "autoencoder", key) for cat in categories]
        ax.barh(y + height / 2, pc, height=height, color=_PATCHCORE, label="PatchCore")
        ax.barh(y - height / 2, ae, height=height, color=_AE, label="Autoencoder")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([c.replace("_", " ") for c in categories])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _lookup(rows: list[dict], category: str, method: str, key: str) -> float:
    for row in rows:
        if row["category"] == category and row["method"] == method:
            value = row.get(key)
            if value is None:
                return 0.0
            return float(value)
    return 0.0
