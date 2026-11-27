"""PatchCore (Roth et al., CVPR 2022) with a WideResNet-50 memory bank.

Normal images only. Each image becomes a grid of locally pooled patch
descriptors from layer2 and layer3. A greedy coreset keeps a fraction of
those patches. A test patch is scored by its L2 distance to the nearest
memory vector. The image score reweights the worst patch by how isolated
its nearest memory vector is, which is the softmax form of the paper's
neighbourhood correction (also what anomalib implements).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from tqdm import tqdm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_LAYER_ORDER = ("layer1", "layer2", "layer3", "layer4")


def imagenet_normalize(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = images.new_tensor(IMAGENET_STD)[None, :, None, None]
    return (images - mean) / std


class FeatureExtractor(torch.nn.Module):
    """Frozen ImageNet WideResNet-50. Forward stops at the deepest hooked stage."""

    def __init__(self, layers: tuple[str, ...]):
        super().__init__()
        unknown = [name for name in layers if name not in _LAYER_ORDER]
        if unknown:
            raise ValueError(f"Unsupported layers {unknown}. Choose from {_LAYER_ORDER}.")
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
        network = wide_resnet50_2(weights=weights)
        network.eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        self.net = network.to(memory_format=torch.channels_last)
        self.layers = tuple(layers)
        self.deepest = max(self.layers, key=_LAYER_ORDER.index)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        net = self.net
        x = imagenet_normalize(images).to(memory_format=torch.channels_last)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        features: dict[str, torch.Tensor] = {}
        for name in _LAYER_ORDER:
            x = getattr(net, name)(x)
            if name in self.layers:
                features[name] = x
            if name == self.deepest:
                break
        return features


def embed_patches(
    maps: dict[str, torch.Tensor],
    layers: tuple[str, ...],
    neighborhood: int,
    embed_dim: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Average-pool a local neighbourhood, align maps, and concatenate.

    Returns a tensor of shape (B, H, W, C) and the patch grid size.
    ``embed_dim <= 0`` keeps the concatenated width.
    """
    if neighborhood > 1:
        padding = neighborhood // 2
        maps = {
            name: F.avg_pool2d(feat, kernel_size=neighborhood, stride=1, padding=padding)
            for name, feat in maps.items()
        }
    ordered = [maps[name] for name in layers]
    target = max(feat.shape[-2:] for feat in ordered)
    aligned = []
    for feat in ordered:
        if feat.shape[-2:] != target:
            feat = F.interpolate(feat, size=target, mode="bilinear", align_corners=False)
        aligned.append(feat.contiguous())
    fused = torch.cat(aligned, dim=1)
    b, channels, height, width = fused.shape
    if embed_dim and embed_dim > 0 and embed_dim != channels:
        flat = fused.permute(0, 2, 3, 1).reshape(b * height * width, 1, channels)
        flat = F.adaptive_avg_pool1d(flat, embed_dim)
        fused_hwc = flat.reshape(b, height, width, embed_dim)
    else:
        fused_hwc = fused.permute(0, 2, 3, 1).contiguous()
    return fused_hwc, (height, width)


def greedy_coreset_indices(features: torch.Tensor, n_select: int, proj_dim: int, seed: int) -> np.ndarray:
    """Greedy k-center on a Johnson-Lindenstrauss projection of ``features``.

    Indices point at the original rows. Selection uses squared Euclidean
    distance in the projected space, which does not change the argmax.
    """
    features = features.detach().float().cpu().contiguous()
    n, dim = features.shape
    n_select = int(max(1, min(int(n_select), n)))
    if n_select >= n:
        return np.arange(n, dtype=np.int64)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    proj_dim = int(min(proj_dim, dim))
    projection = torch.randn(dim, proj_dim, generator=generator)
    projection /= proj_dim ** 0.5
    projected = features @ projection
    norms = (projected * projected).sum(dim=1)
    start = int(torch.randint(0, n, (1,), generator=generator).item())
    selected = torch.empty(n_select, dtype=torch.long)
    selected[0] = start
    min_dist = norms + norms[start] - 2.0 * (projected @ projected[start])
    min_dist[start] = -1.0
    for i in range(1, n_select):
        nxt = int(torch.argmax(min_dist).item())
        selected[i] = nxt
        dist = norms + norms[nxt] - 2.0 * (projected @ projected[nxt])
        torch.minimum(min_dist, dist, out=min_dist)
        min_dist[nxt] = -1.0
        if i % 2000 == 0:
            print(f"    coreset {i}/{n_select}", flush=True)
    indices = selected.numpy()
    if np.unique(indices).size != n_select:
        raise RuntimeError("coreset selected duplicate indices")
    return indices


def random_indices(n: int, n_select: int, seed: int) -> np.ndarray:
    n_select = int(max(1, min(int(n_select), n)))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=n_select, replace=False).astype(np.int64))


def _nearest(queries: torch.Tensor, memory: torch.Tensor, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    distances = []
    indices = []
    for start in range(0, queries.shape[0], chunk):
        block = torch.cdist(queries[start : start + chunk], memory)
        value, index = block.min(dim=1)
        distances.append(value)
        indices.append(index)
    return torch.cat(distances), torch.cat(indices)


def reweighted_image_scores(
    patch_scores: torch.Tensor,
    nn_index: torch.Tensor,
    patch_features: torch.Tensor,
    memory: torch.Tensor,
    neighbors: int,
) -> torch.Tensor:
    """Reweight the worst patch in each image.

    ``weight = 1 - softmax(distances to the neighbour's support)[nearest]``.
    With a single neighbour this is just the max patch distance.
    """
    batch, _, _ = patch_scores.shape
    flat_scores = patch_scores.reshape(batch, -1)
    position = flat_scores.argmax(dim=1)
    score = flat_scores[torch.arange(batch), position]
    k = int(min(max(neighbors, 1), memory.shape[0]))
    if k == 1:
        return score
    nn = nn_index.reshape(batch, -1)[torch.arange(batch), position]
    query = patch_features.reshape(batch, -1, patch_features.shape[-1])[torch.arange(batch), position]
    support_dist = torch.cdist(memory[nn], memory)
    support = torch.topk(support_dist, k=k, largest=False).indices
    support_vectors = memory[support]
    query_dist = torch.linalg.norm(query[:, None, :] - support_vectors, dim=2)
    weight = (1.0 - torch.softmax(query_dist, dim=1))[:, 0]
    return weight * score


@dataclass
class PatchCorePrediction:
    image_scores: np.ndarray
    image_scores_plain: np.ndarray
    anomaly_maps: np.ndarray
    anomaly_maps_raw: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    images: np.ndarray
    paths: list[str]
    defects: list[str]
    seconds: float
    ms_backbone: float
    ms_search: float


class PatchCore:
    def __init__(
        self,
        layers: tuple[str, ...] = ("layer2", "layer3"),
        embed_dim: int = 0,
        coreset_ratio: float = 0.01,
        sampler: str = "coreset",
        neighborhood: int = 3,
        reweight_neighbors: int = 9,
        proj_dim: int = 128,
        gaussian_sigma: float = 4.0,
        seed: int = 42,
        batch_size: int = 8,
        num_workers: int = 0,
    ):
        self.layers = tuple(layers)
        self.embed_dim = int(embed_dim)
        self.coreset_ratio = float(coreset_ratio)
        self.sampler = sampler
        self.neighborhood = int(neighborhood)
        self.reweight_neighbors = int(reweight_neighbors)
        self.proj_dim = int(proj_dim)
        self.gaussian_sigma = float(gaussian_sigma)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.extractor: FeatureExtractor | None = None
        self.memory: torch.Tensor | None = None
        self.spatial: tuple[int, int] | None = None
        self.train_features: torch.Tensor | None = None
        self.n_patches_full = 0
        self.fit_seconds = 0.0
        self.memory_seconds = 0.0

    def _loader(self, dataset) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
        )

    def _ensure_extractor(self) -> FeatureExtractor:
        if self.extractor is None:
            self.extractor = FeatureExtractor(self.layers)
        return self.extractor

    @torch.inference_mode()
    def extract(self, dataset) -> tuple[torch.Tensor, tuple[int, int], dict]:
        extractor = self._ensure_extractor()
        loader = self._loader(dataset)
        feats = None
        cursor = 0
        spatial = None
        backbone_seconds = 0.0
        n_images = 0
        for batch in tqdm(loader, desc="embed", leave=False):
            images = batch["image"]
            n_images += int(images.shape[0])
            started = time.perf_counter()
            maps = extractor(images)
            patches, spatial = embed_patches(maps, self.layers, self.neighborhood, self.embed_dim)
            backbone_seconds += time.perf_counter() - started
            flat = patches.reshape(-1, patches.shape[-1]).cpu().float()
            if feats is None:
                per_image = flat.shape[0] // images.shape[0]
                feats = torch.empty((len(dataset) * per_image, flat.shape[1]), dtype=torch.float32)
            feats[cursor : cursor + flat.shape[0]] = flat
            cursor += int(flat.shape[0])
        if feats is None or spatial is None:
            raise RuntimeError("empty dataset")
        feats = feats[:cursor].contiguous()
        meta = {
            "n_images": n_images,
            "backbone_seconds": backbone_seconds,
            "ms_backbone_per_image": 1000.0 * backbone_seconds / max(n_images, 1),
            "embed_dim": int(feats.shape[1]),
            "spatial": [int(spatial[0]), int(spatial[1])],
        }
        return feats, spatial, meta

    def fit(self, dataset, keep_features: bool = False) -> dict:
        started = time.perf_counter()
        feats, spatial, meta = self.extract(dataset)
        self.spatial = spatial
        info = self.build_memory(feats)
        if keep_features:
            self.train_features = feats
        else:
            del feats
        self.fit_seconds = time.perf_counter() - started
        info["fit_seconds"] = self.fit_seconds
        info.update(meta)
        info["layers"] = list(self.layers)
        return info

    def build_memory(self, feats: torch.Tensor) -> dict:
        if self.spatial is None:
            raise RuntimeError("spatial size is unknown")
        self.n_patches_full = int(feats.shape[0])
        n_select = int(round(self.n_patches_full * self.coreset_ratio))
        n_select = max(1, min(n_select, self.n_patches_full))
        if self.sampler == "all":
            n_select = self.n_patches_full
        started = time.perf_counter()
        if self.sampler == "coreset":
            chosen = greedy_coreset_indices(feats, n_select, self.proj_dim, self.seed)
        elif self.sampler == "random":
            chosen = random_indices(self.n_patches_full, n_select, self.seed)
        elif self.sampler == "all":
            chosen = np.arange(self.n_patches_full, dtype=np.int64)
        else:
            raise ValueError(f"unknown sampler {self.sampler!r}")
        self.memory = feats[chosen].contiguous()
        self.memory_seconds = time.perf_counter() - started
        return {
            "sampler": self.sampler,
            "coreset_ratio": self.coreset_ratio,
            "n_patches_full": self.n_patches_full,
            "n_memory": int(self.memory.shape[0]),
            "embed_dim": int(self.memory.shape[1]),
            "memory_seconds": self.memory_seconds,
            "spatial": [int(self.spatial[0]), int(self.spatial[1])],
            "layers": list(self.layers),
        }

    @torch.inference_mode()
    def score_images(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Score a batch of images already resized to the training resolution.

        ``images`` is float32, shape (B, 3, H, W), values in [0, 1].
        Returns the reweighted image score for each image and the smoothed
        anomaly map at image resolution.
        """
        if self.memory is None or self.spatial is None:
            raise RuntimeError("Call fit() or load a memory bank before score_images().")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected (B, 3, H, W), got {tuple(images.shape)}")
        extractor = self._ensure_extractor()
        maps = extractor(images)
        patches, spatial = embed_patches(maps, self.layers, self.neighborhood, self.embed_dim)
        if spatial != self.spatial:
            raise RuntimeError(f"patch grid changed from {self.spatial} to {spatial}")
        flat = patches.reshape(-1, patches.shape[-1]).cpu().float()
        distances, nn_index = _nearest(flat, self.memory)
        batch_size = int(images.shape[0])
        height, width = spatial
        channels = flat.shape[1]
        score_map = distances.reshape(batch_size, height, width)
        nn_map = nn_index.reshape(batch_size, height, width)
        feat_map = flat.reshape(batch_size, height, width, channels)
        weighted = reweighted_image_scores(
            score_map, nn_map, feat_map, self.memory, self.reweight_neighbors
        )
        _raw, smooth = _upsample_maps(
            score_map, (int(images.shape[-2]), int(images.shape[-1])), self.gaussian_sigma
        )
        return weighted.numpy().astype(np.float64), smooth.astype(np.float32)

    @torch.inference_mode()
    def predict(self, dataset) -> PatchCorePrediction:
        if self.memory is None or self.spatial is None:
            raise RuntimeError("Call fit() or build_memory() before predict().")
        extractor = self._ensure_extractor()
        loader = self._loader(dataset)
        image_scores = []
        image_scores_plain = []
        maps_smooth = []
        maps_raw = []
        labels = []
        masks = []
        images = []
        paths: list[str] = []
        defects: list[str] = []
        backbone_seconds = 0.0
        search_seconds = 0.0
        n_images = 0
        memory = self.memory
        started = time.perf_counter()
        for batch in tqdm(loader, desc="score", leave=False):
            batch_images = batch["image"]
            batch_size = int(batch_images.shape[0])
            n_images += batch_size
            t0 = time.perf_counter()
            maps = extractor(batch_images)
            patches, spatial = embed_patches(maps, self.layers, self.neighborhood, self.embed_dim)
            backbone_seconds += time.perf_counter() - t0
            if spatial != self.spatial:
                raise RuntimeError(f"patch grid changed from {self.spatial} to {spatial}")
            flat = patches.reshape(-1, patches.shape[-1]).cpu().float()
            t1 = time.perf_counter()
            distances, nn_index = _nearest(flat, memory)
            height, width = spatial
            channels = flat.shape[1]
            score_map = distances.reshape(batch_size, height, width)
            nn_map = nn_index.reshape(batch_size, height, width)
            feat_map = flat.reshape(batch_size, height, width, channels)
            plain = score_map.amax(dim=(1, 2))
            weighted = reweighted_image_scores(
                score_map, nn_map, feat_map, memory, self.reweight_neighbors
            )
            search_seconds += time.perf_counter() - t1
            raw, smooth = _upsample_maps(
                score_map, (batch_images.shape[-2], batch_images.shape[-1]), self.gaussian_sigma
            )
            image_scores.append(weighted.numpy())
            image_scores_plain.append(plain.numpy())
            maps_smooth.append(smooth)
            maps_raw.append(raw)
            labels.append(batch["label"].numpy())
            masks.append(batch["mask"].numpy())
            rgb = (batch_images.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            images.append(rgb)
            paths.extend(list(batch["path"]))
            defects.extend(list(batch["defect"]))
        elapsed = time.perf_counter() - started
        return PatchCorePrediction(
            image_scores=np.concatenate(image_scores).astype(np.float64),
            image_scores_plain=np.concatenate(image_scores_plain).astype(np.float64),
            anomaly_maps=np.concatenate(maps_smooth).astype(np.float32),
            anomaly_maps_raw=np.concatenate(maps_raw).astype(np.float32),
            labels=np.concatenate(labels).astype(np.int64),
            masks=np.concatenate(masks).astype(np.uint8),
            images=np.concatenate(images),
            paths=paths,
            defects=defects,
            seconds=elapsed,
            ms_backbone=1000.0 * backbone_seconds / max(n_images, 1),
            ms_search=1000.0 * search_seconds / max(n_images, 1),
        )


def _upsample_maps(
    patch_scores: torch.Tensor, image_size: tuple[int, int], sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    up = F.interpolate(patch_scores[:, None], size=image_size, mode="bilinear", align_corners=False)
    raw = up[:, 0].numpy().astype(np.float32)
    if sigma and sigma > 0:
        smooth = np.stack([gaussian_filter(m, sigma=sigma) for m in raw], axis=0).astype(np.float32)
    else:
        smooth = raw
    return raw, smooth
