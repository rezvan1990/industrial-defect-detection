"""Convolutional autoencoder baseline.

Trained only on good images. The anomaly signal is the pixel-wise squared
reconstruction error. This is the simple reconstruction baseline from the
MVTec papers: no memory bank, no pretrained backbone, just an MSE fit to
normal appearance.

The image score is the maximum of the smoothed error map. A mean would be
dominated by the background whenever a defect covers only a small part of
the frame. The mean is still computed and stored, so that choice can be
checked.

The bottleneck is deliberately small (14x14x32 at 224 input) so the network
cannot memorize every pixel of the training set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))


@dataclass
class AutoencoderPrediction:
    image_scores: np.ndarray
    image_scores_mean: np.ndarray
    anomaly_maps: np.ndarray
    anomaly_maps_raw: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    images: np.ndarray
    paths: list[str]
    defects: list[str]
    seconds: float
    ms_per_image: float


class AutoencoderDetector:
    def __init__(
        self,
        epochs: int = 20,
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        gaussian_sigma: float = 4.0,
        seed: int = 42,
        num_workers: int = 0,
    ):
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.gaussian_sigma = float(gaussian_sigma)
        self.seed = int(seed)
        self.num_workers = int(num_workers)
        self.model = ConvAutoencoder()
        self.loss_curve: list[float] = []
        self.fit_seconds = 0.0

    def fit(self, dataset) -> dict:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            generator=generator,
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()
        self.loss_curve = []
        started = time.perf_counter()
        self.model.train()
        for epoch in range(self.epochs):
            total = 0.0
            count = 0
            for batch in loader:
                images = batch["image"]
                optimizer.zero_grad(set_to_none=True)
                recon = self.model(images)
                loss = loss_fn(recon, images)
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * images.shape[0]
                count += int(images.shape[0])
            mean_loss = total / max(count, 1)
            self.loss_curve.append(mean_loss)
            print(f"    ae epoch {epoch + 1}/{self.epochs}  mse {mean_loss:.6f}", flush=True)
        self.fit_seconds = time.perf_counter() - started
        return {
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "final_train_loss": self.loss_curve[-1] if self.loss_curve else None,
            "loss_curve": list(self.loss_curve),
            "fit_seconds": self.fit_seconds,
        }

    @torch.inference_mode()
    def predict(self, dataset) -> AutoencoderPrediction:
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        self.model.eval()
        image_scores = []
        image_scores_mean = []
        maps_smooth = []
        maps_raw = []
        labels = []
        masks = []
        images = []
        paths: list[str] = []
        defects: list[str] = []
        n_images = 0
        started = time.perf_counter()
        for batch in tqdm(loader, desc="ae-score", leave=False):
            batch_images = batch["image"]
            n_images += int(batch_images.shape[0])
            recon = self.model(batch_images)
            # Per-pixel MSE, averaged over RGB. Image score is the mean error.
            error = ((recon - batch_images) ** 2).mean(dim=1)
            raw = error.numpy().astype(np.float32)
            if self.gaussian_sigma and self.gaussian_sigma > 0:
                smooth = np.stack(
                    [gaussian_filter(m, sigma=self.gaussian_sigma) for m in raw], axis=0
                ).astype(np.float32)
            else:
                smooth = raw
            # Max of the map that pixel metrics see. Mean is kept as a reference.
            image_scores.append(smooth.reshape(smooth.shape[0], -1).max(axis=1))
            image_scores_mean.append(raw.reshape(raw.shape[0], -1).mean(axis=1))
            maps_raw.append(raw)
            maps_smooth.append(smooth)
            labels.append(batch["label"].numpy())
            masks.append(batch["mask"].numpy())
            rgb = (batch_images.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            images.append(rgb)
            paths.extend(list(batch["path"]))
            defects.extend(list(batch["defect"]))
        elapsed = time.perf_counter() - started
        return AutoencoderPrediction(
            image_scores=np.concatenate(image_scores).astype(np.float64),
            image_scores_mean=np.concatenate(image_scores_mean).astype(np.float64),
            anomaly_maps=np.concatenate(maps_smooth).astype(np.float32),
            anomaly_maps_raw=np.concatenate(maps_raw).astype(np.float32),
            labels=np.concatenate(labels).astype(np.int64),
            masks=np.concatenate(masks).astype(np.uint8),
            images=np.concatenate(images),
            paths=paths,
            defects=defects,
            seconds=elapsed,
            ms_per_image=1000.0 * elapsed / max(n_images, 1),
        )
