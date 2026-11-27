"""Run one MVTec category and, when asked, the layer and coreset ablations."""

from __future__ import annotations

import gc
import json
import platform
from pathlib import Path

import numpy as np
import torch

from iad.autoencoder import AutoencoderDetector
from iad.data import MVTecDataset
from iad.metrics import image_auroc, pixel_auroc, pro_auc, threshold_study
from iad.patchcore import PatchCore
from iad.seed import set_seed
from iad.visualize import save_qualitative, select_examples


def environment_info(cfg: dict) -> dict:
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor() or "unknown"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "cpu": cpu,
        "cpu_count": int(torch.get_num_threads()),
        "seed": int(cfg["seed"]),
        "image_size": int(cfg["image_size"]),
    }


def run_category(
    category: str,
    cfg: dict,
    methods: list[str],
    ablation: bool,
    results_dir: Path,
    assets_dir: Path,
) -> dict:
    seed = int(cfg["seed"])
    image_size = int(cfg["image_size"])
    data_root = cfg["data_root"]
    set_seed(seed)
    train_ds = MVTecDataset(data_root, category, "train", image_size)
    test_ds = MVTecDataset(data_root, category, "test", image_size)
    n_anomaly = sum(label == 1 for _, _, label, _ in test_ds.samples)
    print(
        f"[{category}] train {len(train_ds)}  test {len(test_ds)}  anomalous {n_anomaly}",
        flush=True,
    )
    record: dict = {
        "category": category,
        "seed": seed,
        "image_size": image_size,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "n_test_anomaly": n_anomaly,
        "positive_mask_pixels": None,
    }
    pc_test = None
    ae_test = None

    if "patchcore" in methods:
        set_seed(seed)
        pc_cfg = cfg["patchcore"]
        model = PatchCore(
            layers=tuple(pc_cfg["layers"]),
            embed_dim=int(pc_cfg["embed_dim"]),
            coreset_ratio=float(pc_cfg["coreset_ratio"]),
            sampler=pc_cfg["sampler"],
            neighborhood=int(pc_cfg["neighborhood"]),
            reweight_neighbors=int(pc_cfg["reweight_neighbors"]),
            proj_dim=int(pc_cfg["proj_dim"]),
            gaussian_sigma=float(pc_cfg["gaussian_sigma"]),
            seed=seed,
            batch_size=int(cfg["batch_size"]),
            num_workers=int(cfg["num_workers"]),
        )
        print(f"[{category}] PatchCore fit", flush=True)
        fit_info = model.fit(train_ds, keep_features=ablation)
        print(
            f"[{category}] memory {fit_info['n_memory']} / {fit_info['n_patches_full']} "
            f"dim {fit_info['embed_dim']}  fit {fit_info['fit_seconds']:.1f}s",
            flush=True,
        )
        pc_test = model.predict(test_ds)
        print(f"[{category}] PatchCore score train images for thresholds", flush=True)
        pc_train = model.predict(train_ds)
        pc_metrics = _score_block(pc_test, plain_scores=pc_test.image_scores_plain)
        pc_metrics["threshold"] = threshold_study(
            pc_train.image_scores,
            pc_train.anomaly_maps,
            pc_test.labels,
            pc_test.image_scores,
            pc_test.masks,
            pc_test.anomaly_maps,
        )
        pc_metrics.update(
            {
                "layers": fit_info["layers"],
                "sampler": fit_info["sampler"],
                "coreset_ratio": fit_info["coreset_ratio"],
                "n_patches_full": fit_info["n_patches_full"],
                "n_memory": fit_info["n_memory"],
                "embed_dim": fit_info["embed_dim"],
                "spatial": fit_info["spatial"],
                "fit_seconds": fit_info["fit_seconds"],
                "memory_seconds": fit_info["memory_seconds"],
                "backbone_seconds_train": fit_info["backbone_seconds"],
                "predict_seconds": pc_test.seconds,
                "ms_per_image": pc_test.ms_backbone + pc_test.ms_search,
                "ms_backbone": pc_test.ms_backbone,
                "ms_search": pc_test.ms_search,
                "reweight_neighbors": int(pc_cfg["reweight_neighbors"]),
                "gaussian_sigma": float(pc_cfg["gaussian_sigma"]),
                "image_scores": pc_test.image_scores.tolist(),
                "image_scores_plain": pc_test.image_scores_plain.tolist(),
                "image_labels": pc_test.labels.tolist(),
                "paths": pc_test.paths,
            }
        )
        record["patchcore"] = pc_metrics
        _print_metrics(category, "patchcore", pc_metrics)
        if ablation:
            record_ablation = _run_ablation(category, cfg, model, train_ds, test_ds, pc_test)
            _write_json(results_dir / f"ablation_{category}.json", record_ablation)
            model.train_features = None
        del pc_train
        model.extractor = None
        model.memory = None
        del model
        gc.collect()

    if "ae" in methods:
        set_seed(seed)
        ae_cfg = cfg["autoencoder"]
        ae = AutoencoderDetector(
            epochs=int(ae_cfg["epochs"]),
            batch_size=int(ae_cfg["batch_size"]),
            lr=float(ae_cfg["lr"]),
            weight_decay=float(ae_cfg["weight_decay"]),
            gaussian_sigma=float(ae_cfg["gaussian_sigma"]),
            seed=seed,
            num_workers=int(cfg["num_workers"]),
        )
        print(f"[{category}] autoencoder fit", flush=True)
        fit_info = ae.fit(train_ds)
        ae_test = ae.predict(test_ds)
        ae_train = ae.predict(train_ds)
        ae_metrics = _score_block(ae_test, plain_scores=None)
        ae_metrics["image_auroc_mean"] = _maybe(image_auroc(ae_test.labels, ae_test.image_scores_mean))
        ae_metrics["image_scores_mean"] = ae_test.image_scores_mean.tolist()
        ae_metrics["threshold"] = threshold_study(
            ae_train.image_scores,
            ae_train.anomaly_maps,
            ae_test.labels,
            ae_test.image_scores,
            ae_test.masks,
            ae_test.anomaly_maps,
        )
        ae_metrics.update(
            {
                "epochs": fit_info["epochs"],
                "lr": fit_info["lr"],
                "weight_decay": fit_info["weight_decay"],
                "batch_size": fit_info["batch_size"],
                "final_train_loss": fit_info["final_train_loss"],
                "loss_curve": fit_info["loss_curve"],
                "fit_seconds": fit_info["fit_seconds"],
                "predict_seconds": ae_test.seconds,
                "ms_per_image": ae_test.ms_per_image,
                "gaussian_sigma": float(ae_cfg["gaussian_sigma"]),
                "image_scores": ae_test.image_scores.tolist(),
                "image_labels": ae_test.labels.tolist(),
                "paths": ae_test.paths,
            }
        )
        record["autoencoder"] = ae_metrics
        _print_metrics(category, "autoencoder", ae_metrics)
        del ae_train
        del ae
        gc.collect()

    images = None
    masks = None
    labels = None
    defects = None
    pc_maps = None
    ae_maps = None
    if pc_test is not None:
        images, masks, labels, defects = pc_test.images, pc_test.masks, pc_test.labels, pc_test.defects
        pc_maps = pc_test.anomaly_maps
        record["positive_mask_pixels"] = int(pc_test.masks.sum())
    if ae_test is not None:
        images, masks, labels, defects = ae_test.images, ae_test.masks, ae_test.labels, ae_test.defects
        ae_maps = ae_test.anomaly_maps
        record["positive_mask_pixels"] = int(ae_test.masks.sum())
    if pc_test is not None and ae_test is not None:
        if not np.array_equal(pc_test.labels, ae_test.labels) or pc_test.paths != ae_test.paths:
            raise RuntimeError("PatchCore and the autoencoder did not see the test set in the same order")
    if images is not None:
        indices = select_examples(defects, labels, limit=3)
        if indices:
            save_qualitative(
                assets_dir / f"{category}.png",
                category,
                images,
                masks,
                indices,
                defects,
                patchcore_maps=pc_maps,
                ae_maps=ae_maps,
            )
            record["figure"] = f"assets/{category}.png"
            record["figure_rows"] = [defects[i] for i in indices]

    _write_json(results_dir / f"{category}.json", record)
    return record


def _run_ablation(category, cfg, model: PatchCore, train_ds, test_ds, main_pred) -> dict:
    """Layer sweep and coreset-vs-random sweep. Main features are reused for the latter."""
    seed = int(cfg["seed"])
    pc_cfg = cfg["patchcore"]
    out: dict = {"category": category, "seed": seed, "layers": [], "coreset": [], "smoothing": {}, "reweight": {}}
    feats = model.train_features
    spatial = model.spatial
    if feats is None or spatial is None:
        raise RuntimeError("ablation needs the training features")

    print(f"[{category}] ablation: coreset ratio and random control", flush=True)
    for ratio in cfg["ablation_coreset_ratios"]:
        for sampler in cfg["ablation_samplers"]:
            variant = PatchCore(
                layers=model.layers,
                embed_dim=model.embed_dim,
                coreset_ratio=float(ratio),
                sampler=sampler,
                neighborhood=model.neighborhood,
                reweight_neighbors=model.reweight_neighbors,
                proj_dim=model.proj_dim,
                gaussian_sigma=model.gaussian_sigma,
                seed=seed,
                batch_size=model.batch_size,
                num_workers=model.num_workers,
            )
            variant.extractor = model.extractor
            variant.spatial = spatial
            info = variant.build_memory(feats)
            pred = variant.predict(test_ds)
            metrics = _score_block(pred, plain_scores=pred.image_scores_plain)
            cell = {
                "ratio": float(ratio),
                "sampler": sampler,
                "n_memory": info["n_memory"],
                "n_patches_full": info["n_patches_full"],
                "memory_seconds": info["memory_seconds"],
                "image_auroc": metrics["image_auroc"],
                "image_auroc_plain": metrics["image_auroc_plain"],
                "pixel_auroc": metrics["pixel_auroc"],
                "pro": metrics["pro"],
                "ms_per_image": pred.ms_backbone + pred.ms_search,
                "ms_backbone": pred.ms_backbone,
                "ms_search": pred.ms_search,
            }
            out["coreset"].append(cell)
            print(
                f"  {sampler} {float(ratio):.2f}  n={info['n_memory']}  "
                f"image { _fmt(metrics['image_auroc']) }  "
                f"pixel { _fmt(metrics['pixel_auroc']) }  "
                f"pro { _fmt(metrics['pro']) }  "
                f"search {pred.ms_search:.0f} ms",
                flush=True,
            )
            variant.memory = None
            del pred
            del variant
            gc.collect()

    # The full feature tensor is the bulky object. Drop it before the layer sweep.
    model.train_features = None
    del feats
    gc.collect()

    print(f"[{category}] ablation: backbone layers", flush=True)
    for layers in cfg["ablation_layers"]:
        layers_t = tuple(layers)
        variant = PatchCore(
            layers=layers_t,
            embed_dim=int(pc_cfg["embed_dim"]),
            coreset_ratio=float(pc_cfg["coreset_ratio"]),
            sampler=pc_cfg["sampler"],
            neighborhood=int(pc_cfg["neighborhood"]),
            reweight_neighbors=int(pc_cfg["reweight_neighbors"]),
            proj_dim=int(pc_cfg["proj_dim"]),
            gaussian_sigma=float(pc_cfg["gaussian_sigma"]),
            seed=seed,
            batch_size=int(cfg["batch_size"]),
            num_workers=int(cfg["num_workers"]),
        )
        info = variant.fit(train_ds, keep_features=False)
        pred = variant.predict(test_ds)
        metrics = _score_block(pred, plain_scores=pred.image_scores_plain)
        cell = {
            "layers": list(layers_t),
            "embed_dim": info["embed_dim"],
            "n_memory": info["n_memory"],
            "spatial": info["spatial"],
            "image_auroc": metrics["image_auroc"],
            "pixel_auroc": metrics["pixel_auroc"],
            "pro": metrics["pro"],
            "fit_seconds": info["fit_seconds"],
            "ms_per_image": pred.ms_backbone + pred.ms_search,
        }
        out["layers"].append(cell)
        print(
            f"  layers {list(layers_t)}  image { _fmt(metrics['image_auroc']) }  "
            f"pixel { _fmt(metrics['pixel_auroc']) }  pro { _fmt(metrics['pro']) }",
            flush=True,
        )
        variant.extractor = None
        variant.memory = None
        del pred
        del variant
        gc.collect()

    out["smoothing"] = {
        "sigma": float(pc_cfg["gaussian_sigma"]),
        "pixel_auroc_smooth": _maybe(pixel_auroc(main_pred.masks, main_pred.anomaly_maps)),
        "pro_smooth": _maybe(pro_auc(main_pred.masks, main_pred.anomaly_maps)),
        "pixel_auroc_raw": _maybe(pixel_auroc(main_pred.masks, main_pred.anomaly_maps_raw)),
        "pro_raw": _maybe(pro_auc(main_pred.masks, main_pred.anomaly_maps_raw)),
    }
    out["reweight"] = {
        "neighbors": int(pc_cfg["reweight_neighbors"]),
        "image_auroc_reweighted": _maybe(image_auroc(main_pred.labels, main_pred.image_scores)),
        "image_auroc_plain_max": _maybe(image_auroc(main_pred.labels, main_pred.image_scores_plain)),
    }
    return out


def _score_block(pred, plain_scores) -> dict:
    block = {
        "image_auroc": _maybe(image_auroc(pred.labels, pred.image_scores)),
        "pixel_auroc": _maybe(pixel_auroc(pred.masks, pred.anomaly_maps)),
        "pro": _maybe(pro_auc(pred.masks, pred.anomaly_maps)),
        "pixel_auroc_raw": _maybe(pixel_auroc(pred.masks, pred.anomaly_maps_raw)),
        "pro_raw": _maybe(pro_auc(pred.masks, pred.anomaly_maps_raw)),
    }
    if plain_scores is not None:
        block["image_auroc_plain"] = _maybe(image_auroc(pred.labels, plain_scores))
    return block


def _maybe(value):
    if value is None:
        return None
    return float(value)


def _fmt(value) -> str:
    if value is None:
        return "nan"
    return f"{value:.4f}"


def _print_metrics(category: str, method: str, metrics: dict) -> None:
    print(
        f"RESULT {category} {method} "
        f"image_auroc={_fmt(metrics['image_auroc'])} "
        f"pixel_auroc={_fmt(metrics['pixel_auroc'])} "
        f"pro={_fmt(metrics['pro'])} "
        f"ms={metrics.get('ms_per_image', float('nan')):.1f}",
        flush=True,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(_jsonify(payload), handle, indent=2)
        handle.write("\n")


def _jsonify(value):
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
