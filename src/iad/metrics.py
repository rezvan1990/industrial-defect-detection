"""Image AUROC, pixel AUROC, PRO, and thresholded F1.

PRO follows Bergmann et al.: the average overlap of each ground-truth
connected component, integrated over false-positive rates from 0 to 0.3
and divided by 0.3. Components use 8-connectivity.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score


def image_auroc(labels, scores) -> float | None:
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    if not np.isfinite(scores).all():
        return None
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks, maps) -> float | None:
    labels = np.concatenate([np.asarray(m).ravel() for m in masks]).astype(np.uint8)
    scores = np.concatenate([np.asarray(a).ravel() for a in maps]).astype(np.float64)
    if labels.size == 0 or labels.min() == labels.max():
        return None
    if not np.isfinite(scores).all():
        return None
    return float(roc_auc_score(labels, scores))


def pro_auc(masks, maps, fpr_limit: float = 0.3, num_thresholds: int = 400) -> float | None:
    """Normalized area under the per-region overlap curve up to ``fpr_limit``."""
    masks_b = [np.asarray(m).astype(bool) for m in masks]
    maps_f = [np.asarray(a, dtype=np.float64) for a in maps]
    structure = np.ones((3, 3), dtype=int)
    negative_chunks: list[np.ndarray] = []
    regions: list[np.ndarray] = []
    for anomaly_map, ground_truth in zip(maps_f, masks_b):
        if anomaly_map.shape != ground_truth.shape:
            raise ValueError(f"map shape {anomaly_map.shape} != mask shape {ground_truth.shape}")
        negative_chunks.append(anomaly_map[~ground_truth].ravel())
        if not ground_truth.any():
            continue
        labeled, count = label(ground_truth, structure=structure)
        for region_id in range(1, count + 1):
            values = anomaly_map[labeled == region_id]
            if values.size:
                regions.append(np.sort(values))
    if not regions or not negative_chunks:
        return None
    negative = np.sort(np.concatenate(negative_chunks))
    if negative.size == 0:
        return None
    hi = max(float(negative[-1]), max(float(r[-1]) for r in regions))
    lo = min(float(negative[0]), min(float(r[0]) for r in regions))
    if not np.isfinite(hi) or not np.isfinite(lo):
        return None
    if hi == lo:
        # One score for every pixel: FPR jumps from 0 to 1 and the
        # interpolated overlap equals the FPR. Integral / limit = limit / 2.
        return float(fpr_limit / 2.0)
    pad = max(1e-9, 1e-6 * (abs(hi) + 1.0))
    thresholds = np.linspace(hi + pad, lo - pad, int(num_thresholds))
    n_negative = negative.size
    fprs = np.empty(thresholds.size, dtype=np.float64)
    pros = np.empty(thresholds.size, dtype=np.float64)
    for i, threshold in enumerate(thresholds):
        fprs[i] = (n_negative - np.searchsorted(negative, threshold, side="left")) / n_negative
        overlaps = [
            (region.size - np.searchsorted(region, threshold, side="left")) / region.size
            for region in regions
        ]
        pros[i] = float(np.mean(overlaps))
    order = np.argsort(fprs, kind="mergesort")
    fprs = fprs[order]
    pros = pros[order]
    within = fprs <= fpr_limit + 1e-12
    if not np.any(within):
        return 0.0
    f_kept = fprs[within]
    p_kept = pros[within]
    if f_kept[-1] < fpr_limit and np.any(fprs > fpr_limit):
        cross = int(np.argmax(fprs > fpr_limit))
        f1, f2 = float(fprs[cross - 1]), float(fprs[cross])
        p1, p2 = float(pros[cross - 1]), float(pros[cross])
        if f2 > f1:
            p_limit = p1 + (p2 - p1) * (fpr_limit - f1) / (f2 - f1)
        else:
            p_limit = p2
        f_kept = np.append(f_kept, fpr_limit)
        p_kept = np.append(p_kept, p_limit)
    area = float(np.trapezoid(p_kept, f_kept))
    return area / fpr_limit


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0.0:
        return 0.0, precision, recall
    return 2.0 * precision * recall / (precision + recall), precision, recall


def image_f1_at(labels, scores, threshold: float) -> dict:
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    tp = int(np.logical_and(predicted, labels == 1).sum())
    fp = int(np.logical_and(predicted, labels == 0).sum())
    fn = int(np.logical_and(~predicted, labels == 1).sum())
    f1, precision, recall = _f1(tp, fp, fn)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def best_image_f1(labels, scores) -> dict:
    """Exact best F1 over thresholds at the distinct score values."""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)
    labels = labels[order]
    scores = scores[order]
    # Walk from high scores to low so each step adds one tied group as positives.
    labels = labels[::-1]
    scores = scores[::-1]
    n_pos = int((labels == 1).sum())
    change = np.flatnonzero(np.diff(scores)) + 1
    ends = np.concatenate([change, [labels.size]])
    tp = fp = 0
    best: dict | None = None
    start = 0
    for end in ends:
        chunk = labels[start:end]
        tp += int((chunk == 1).sum())
        fp += int((chunk == 0).sum())
        f1, precision, recall = _f1(tp, fp, n_pos - tp)
        if best is None or f1 > best["f1"]:
            best = {
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "threshold": float(scores[start]),
                "tp": tp,
                "fp": fp,
                "fn": n_pos - tp,
            }
        start = int(end)
    return best if best is not None else {"f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 0.0}


def pixel_f1_at(masks, maps, threshold: float) -> dict:
    tp = fp = fn = 0
    for mask, anomaly_map in zip(masks, maps):
        ground_truth = np.asarray(mask).astype(bool)
        predicted = np.asarray(anomaly_map) >= threshold
        tp += int(np.logical_and(predicted, ground_truth).sum())
        fp += int(np.logical_and(predicted, ~ground_truth).sum())
        fn += int(np.logical_and(~predicted, ground_truth).sum())
    f1, precision, recall = _f1(tp, fp, fn)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def best_pixel_f1(masks, maps) -> dict:
    """Exact best pixel F1. Tied scores are accepted together."""
    labels = np.concatenate([np.asarray(m).ravel() for m in masks]).astype(np.uint8)
    scores = np.concatenate([np.asarray(a).ravel() for a in maps]).astype(np.float64)
    order = np.argsort(scores)
    labels = labels[order][::-1]
    scores = scores[order][::-1]
    n_pos = int((labels == 1).sum())
    if n_pos == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 0.0}
    # Group equal scores. diff on millions of pixels is fine; avoid a python loop over pixels.
    if scores.size > 1:
        change = np.flatnonzero(scores[1:] != scores[:-1]) + 1
        ends = np.concatenate([change, [scores.size]])
    else:
        ends = np.array([scores.size])
    # Cumulative counts, then pick the best group end.
    tp_cum = np.cumsum(labels == 1)
    fp_cum = np.cumsum(labels == 0)
    ends = ends.astype(np.int64)
    tp = tp_cum[ends - 1]
    fp = fp_cum[ends - 1]
    fn = n_pos - tp
    precision = np.divide(tp, tp + fp, out=np.zeros(tp.shape, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(tp.shape, dtype=np.float64), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(tp.shape, dtype=np.float64), where=denom > 0)
    best_i = int(np.argmax(f1))
    return {
        "f1": float(f1[best_i]),
        "precision": float(precision[best_i]),
        "recall": float(recall[best_i]),
        "threshold": float(scores[ends[best_i] - 1]),
        "tp": int(tp[best_i]),
        "fp": int(fp[best_i]),
        "fn": int(fn[best_i]),
    }


def threshold_study(train_image_scores, train_maps, test_labels, test_image_scores, test_masks, test_maps) -> dict:
    """Compare label-free thresholds on normal training scores with the test-set oracle.

    The percentile and mean+3std rules never look at a defective image.
    The oracle maximizes F1 on the test set, so it is an upper bound, not a
    threshold you can ship.
    """
    train_image_scores = np.asarray(train_image_scores, dtype=np.float64)
    train_pixels = np.asarray(train_maps, dtype=np.float64).ravel()
    image_p99 = float(np.percentile(train_image_scores, 99))
    image_mean3 = float(train_image_scores.mean() + 3.0 * train_image_scores.std())
    pixel_p99 = float(np.percentile(train_pixels, 99))
    pixel_mean3 = float(train_pixels.mean() + 3.0 * train_pixels.std())
    return {
        "image_p99": image_f1_at(test_labels, test_image_scores, image_p99),
        "image_mean3std": image_f1_at(test_labels, test_image_scores, image_mean3),
        "image_oracle": best_image_f1(test_labels, test_image_scores),
        "pixel_p99": pixel_f1_at(test_masks, test_maps, pixel_p99),
        "pixel_mean3std": pixel_f1_at(test_masks, test_maps, pixel_mean3),
        "pixel_oracle": best_pixel_f1(test_masks, test_maps),
        "train_image_mean": float(train_image_scores.mean()),
        "train_image_std": float(train_image_scores.std()),
        "train_pixel_mean": float(train_pixels.mean()),
        "train_pixel_std": float(train_pixels.std()),
    }
