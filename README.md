# Industrial defect detection

On a production line you mostly photograph good parts. Defects are rare, and the ones that do show up are not a tidy labelled set. This repo trains only on normal images, then answers two questions on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad): is this image defective, and where?

Two models, same images, same metrics:

- **PatchCore** (Roth et al., CVPR 2022) with an ImageNet WideResNet-50. Normal patches go into a memory bank; a test patch is scored by its distance to the nearest stored patch.
- **A convolutional autoencoder** trained to reconstruct good images. The anomaly score is the reconstruction error. No pretrained backbone, no memory bank.

Every number below is from one CPU run of this code, seed 42. I did not copy a table from the paper. Per-category dumps, including the raw image scores, are in `results/`.

## Problem

MVTec AD has 15 categories of industrial objects and textures. Training images are all defect-free. The test set mixes good images with several defect types, and every defect has a pixel mask.

I resize every image to 224×224 (bilinear for the photo, nearest-neighbour for the mask). That is harsh on thin scratches: a defect a few pixels wide can shrink to almost nothing. It is also what makes a full 15-category run practical on CPU.

## Method

PatchCore, as run here:

1. Frozen WideResNet-50, ImageNet weights. The forward pass stops after `layer3`.
2. 3×3 average pool on `layer2` and `layer3`, then bilinear upsample of `layer3` onto the `layer2` grid (28×28) and concatenation. Each patch is 1536-dimensional.
3. Greedy k-center coreset on a 128-d random projection of those patches. The main table keeps **1%** of the training patches. Distances at test time use the original 1536-d vectors, not the projection.
4. Patch score: L2 distance to the nearest memory vector.
5. Image score: the worst patch, reweighted by how isolated its memory neighbour is (9 neighbours, the softmax form of the correction in Roth et al.).
6. Segmentation map: bilinear upsample to 224×224, then a Gaussian with σ = 4.

Image-level AUROC uses the reweighted score. Pixel AUROC and PRO use the smoothed map. PRO is the per-region overlap curve integrated from a false-positive rate of 0 to 0.3 and divided by 0.3, with 8-connected components (Bergmann et al.).

## Baseline

The autoencoder is four stride-2 convolutions down to a 14×14×32 bottleneck and four transposed convolutions back to the image, with a sigmoid at the end. Loss is pixel MSE on images in [0, 1]. Adam, learning rate 10⁻³, weight decay 10⁻⁵, batch 16, 20 epochs, no augmentation. Same seed, same resize.

The image score is the **maximum** of the smoothed error map. A mean is a poor summary when the defect is small, and I measured that: across the 15 categories the mean of the raw error only reaches an image AUROC of 0.582, against 0.686 for the max. Pixel metrics use the same σ = 4 map as PatchCore. Train losses are in each `results/<category>.json`; most categories have flattened out by epoch 20, grid / tile / toothbrush less so.

## What I added

The detector above is PatchCore. The measurements around it are mine, from this run:

- **Which WideResNet stage the memory is built from**, on bottle and carpet: `layer2`, `layer3`, and both.
- **Coreset ratio against a random memory of the same size** (1%, 10%, 25%) on those two categories. Same patch features, only the index changes.
- **Gaussian smoothing on and off** (σ = 4 vs σ = 0) for every category.
- **The paper's image-score reweighting against a plain max distance**, again on every category.
- **A threshold you can set without ever seeing a defect.** On the training images only, take the 99th percentile of scores, and separately mean + 3 standard deviations. Compare the test F1 of those rules with an oracle that maximises F1 on the test set. The oracle is an upper bound, not something you can ship.
- **CPU time**, split into backbone and memory lookup.

## Results

Unweighted mean over all 15 categories. `ms` is average milliseconds per test image on a 4-core Xeon, PyTorch 2.15 CPU, four threads, no GPU.

| Category | PatchCore image | pixel | PRO | ms | AE image | pixel | PRO | ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bottle | 1.000 | 0.985 | 0.933 | 44.6 | 0.700 | 0.737 | 0.429 | 23.3 |
| cable | 0.993 | 0.987 | 0.929 | 43.0 | 0.569 | 0.718 | 0.383 | 46.0 |
| capsule | 0.982 | 0.986 | 0.908 | 39.7 | 0.693 | 0.905 | 0.735 | 43.3 |
| carpet | 0.989 | 0.988 | 0.927 | 45.9 | 0.600 | 0.842 | 0.549 | 38.7 |
| grid | 0.969 | 0.965 | 0.866 | 38.6 | 0.676 | 0.675 | 0.269 | 20.1 |
| hazelnut | 1.000 | 0.987 | 0.929 | 42.4 | 0.966 | 0.975 | 0.903 | 40.8 |
| leather | 1.000 | 0.991 | 0.964 | 46.9 | 0.871 | 0.958 | 0.891 | 38.5 |
| metal_nut | 0.991 | 0.989 | 0.930 | 39.9 | 0.330 | 0.730 | 0.343 | 20.7 |
| pill | 0.946 | 0.982 | 0.932 | 38.9 | 0.605 | 0.876 | 0.801 | 27.3 |
| screw | 0.918 | 0.968 | 0.866 | 45.4 | 0.852 | 0.960 | 0.854 | 18.6 |
| tile | 1.000 | 0.958 | 0.832 | 36.2 | 0.719 | 0.380 | 0.316 | 28.3 |
| toothbrush | 0.911 | 0.987 | 0.848 | 30.7 | 0.472 | 0.761 | 0.374 | 36.5 |
| transistor | 1.000 | 0.981 | 0.947 | 35.0 | 0.427 | 0.600 | 0.378 | 41.7 |
| wood | 0.989 | 0.935 | 0.841 | 37.7 | 0.957 | 0.781 | 0.618 | 40.6 |
| zipper | 0.984 | 0.983 | 0.937 | 44.5 | 0.860 | 0.880 | 0.621 | 18.4 |
| **mean** | **0.978** | **0.978** | **0.906** | **40.6** | **0.686** | **0.785** | **0.564** | **32.2** |

![Image AUROC, pixel AUROC, and PRO for both methods](assets/comparison.png)

PatchCore's image AUROC stays above 0.91 everywhere and is 1.0 on bottle, hazelnut, leather, tile, and transistor. The autoencoder is a real but uneven baseline: it is close on hazelnut, leather, screw, and wood, and it falls over on metal_nut (image AUROC 0.330, which is worse than chance) and on tile, where the pixel AUROC is 0.380. Looking at the maps, the autoencoder often lights up the outline of the part rather than the defect.

Mean PatchCore time is 40.6 ms/image: 31.8 ms in the backbone, 8.8 ms in the 1% memory lookup. Extracting training features and building that bank took 18 s per category on average. The autoencoder takes 163 s to train and 32 ms to score.

### Layers

Same 1% coreset. On bottle, a chipped object, the finer `layer2` grid localizes better and `layer3` adds nothing to the image score. On carpet, `layer2` alone drops the image AUROC to 0.951; the deeper map is what catches "this texture is wrong", and using both is the best image number.

| Layers | bottle image | pixel | PRO | carpet image | pixel | PRO |
| --- | --- | --- | --- | --- | --- | --- |
| layer2 | 1.000 | 0.989 | 0.957 | 0.951 | 0.987 | 0.932 |
| layer3 | 1.000 | 0.978 | 0.886 | 0.987 | 0.985 | 0.894 |
| layer2 + layer3 | 1.000 | 0.985 | 0.933 | 0.989 | 0.988 | 0.927 |

The main table uses both layers, which is the usual PatchCore choice, not the winner of this ablation.

### Coreset size, and a random memory of the same size

Greedy coreset selection did not beat uniform random sampling at the same budget. On bottle the image AUROC is saturated either way. On carpet, a random 1% memory is actually a bit better (0.997 vs 0.989). Growing the coreset from 1% to 25% moves carpet's image AUROC from 0.989 to 0.997 and barely touches pixel AUROC. Lookup cost scales with the bank. On carpet the coreset searches take 8.7 ms, 104 ms, and 282 ms per image. Building the 25% coreset there took 74 s; drawing the random index took 0.1 s.

| Memory | bottle image | pixel | PRO | search ms | carpet image | pixel | PRO | search ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| coreset 1% | 1.000 | 0.985 | 0.933 | 7.9 | 0.989 | 0.988 | 0.927 | 8.7 |
| random 1% | 1.000 | 0.985 | 0.936 | 8.9 | 0.997 | 0.990 | 0.937 | 8.6 |
| coreset 10% | 1.000 | 0.986 | 0.934 | 88 | 0.995 | 0.989 | 0.933 | 104 |
| random 10% | 1.000 | 0.986 | 0.937 | 89 | 0.995 | 0.989 | 0.934 | 110 |
| coreset 25% | 1.000 | 0.986 | 0.933 | 224 | 0.997 | 0.989 | 0.933 | 282 |
| random 25% | 1.000 | 0.986 | 0.936 | 228 | 0.996 | 0.989 | 0.935 | 260 |

I would not spend the coreset pass for a 1% bank on this data. I kept it in the main run because it is part of the method I said I was implementing, and because the comparison is the result.

### Smoothing and reweighting

σ = 4 changes PatchCore very little: mean pixel AUROC 0.977 → 0.978, mean PRO 0.905 → 0.906. It does a lot of the autoencoder's segmentation number: pixel AUROC 0.712 → 0.785, PRO 0.449 → 0.564. The main table is the smoothed one for both, so the autoencoder looks closer to PatchCore than the raw error map is.

Reweighting the worst patch with 9 neighbours does not help. Mean image AUROC is 0.978 with the reweight and 0.979 with the plain max distance. The largest move is screw, where the plain max is better by 0.007.

### Thresholds from good parts only

PatchCore, test-set F1. "p99" and "mean+3std" are computed on training images only. "Oracle" maximises F1 on the test set.

| Category | image p99 | image mean+3std | image oracle | pixel p99 | pixel mean+3std | pixel oracle |
| --- | --- | --- | --- | --- | --- | --- |
| bottle | 0.933 | 0.926 | 1.000 | 0.351 | 0.524 | 0.736 |
| cable | 0.911 | 0.934 | 0.968 | 0.344 | 0.622 | 0.655 |
| capsule | 0.968 | 0.968 | 0.968 | 0.127 | 0.222 | 0.522 |
| carpet | 0.912 | 0.918 | 0.977 | 0.081 | 0.339 | 0.583 |
| grid | 0.933 | 0.949 | 0.966 | 0.042 | 0.139 | 0.312 |
| hazelnut | 0.979 | 0.972 | 1.000 | 0.240 | 0.478 | 0.615 |
| leather | 0.852 | 0.852 | 1.000 | 0.021 | 0.092 | 0.443 |
| metal_nut | 0.963 | 0.968 | 0.984 | 0.659 | 0.830 | 0.851 |
| pill | 0.940 | 0.940 | 0.952 | 0.373 | 0.722 | 0.756 |
| screw | 0.906 | 0.878 | 0.918 | 0.064 | 0.289 | 0.324 |
| tile | 0.949 | 0.960 | 1.000 | 0.311 | 0.587 | 0.613 |
| toothbrush | 0.938 | 0.952 | 0.952 | 0.214 | 0.375 | 0.602 |
| transistor | 0.860 | 0.889 | 1.000 | 0.494 | 0.687 | 0.687 |
| wood | 0.902 | 0.902 | 0.975 | 0.124 | 0.363 | 0.469 |
| zipper | 0.952 | 0.964 | 0.983 | 0.126 | 0.305 | 0.569 |
| **mean** | **0.927** | **0.932** | **0.976** | **0.238** | **0.438** | **0.582** |

For a pass/fail decision, mean + 3 standard deviations on normal image scores is already close to the oracle (0.932 vs 0.976). For a pixel mask it is not. The 99th percentile of normal pixels still fires on about one percent of a good image, and the defects are usually smaller than that. Recall stays high (0.89 to 1.00 across categories) while precision stays low (0.01 to 0.49), so the mean F1 is 0.238. Mean + 3 standard deviations is stricter (mean F1 0.438) and still short of the oracle (0.582). A line that has to paint the defect, rather than just reject the part, does not get a usable mask from normal images alone.

## Figures

Heatmaps are scaled per image, between the 1st and 99th percentile, so a dim defect is still visible. That scaling is for the picture only. Metrics use the raw scores. One row is one defect type (the middle file of that type).

Bottle. PatchCore follows the chip, the small break, and the contamination. The autoencoder answers "bottle rim" and only partly the defect.

![Bottle: image, mask, PatchCore, autoencoder](assets/bottle.png)

Carpet. The three defect types sit under a tight PatchCore blob. The autoencoder finds the color spot and the hole, and is noisier on the cut.

![Carpet: image, mask, PatchCore, autoencoder](assets/carpet.png)

Screw is the weak case. After the resize the ground-truth marks are a few pixels, and the PatchCore heatmap spreads around the part instead of sitting on the scratch. Image AUROC is 0.918, the low end of the table. The autoencoder draws the screw.

![Screw: image, mask, PatchCore, autoencoder](assets/screw.png)

The other categories, same layout:

![cable](assets/cable.png)
![capsule](assets/capsule.png)
![grid](assets/grid.png)
![hazelnut](assets/hazelnut.png)
![leather](assets/leather.png)
![metal_nut](assets/metal_nut.png)
![pill](assets/pill.png)
![tile](assets/tile.png)
![toothbrush](assets/toothbrush.png)
![transistor](assets/transistor.png)
![wood](assets/wood.png)
![zipper](assets/zipper.png)

## Inspection desk

The benchmark above is offline. The online pieces are a small QC loop around the same PatchCore code: an API, a demo, a dashboard, and alerts. Live counts start empty. They are not the MVTec numbers.

```mermaid
flowchart LR
  cam[Camera or upload] --> api[FastAPI /predict]
  demo[Gradio demo] --> api
  api --> model[PatchCore memory bank]
  api --> db[(SQLite inspections)]
  api --> alerts[Alerts]
  alerts --> hook[Webhook]
  alerts --> slack[Slack]
  alerts --> mail[Email]
  alerts --> log[JSON log]
  db --> dash[Streamlit dashboard]
  dash --> calc["Savings calculator (estimate)"]
```

![Same layout as a static diagram](assets/architecture.png)

`docker compose up --build` starts three services: the API on port 8000, the Gradio demo on 7860, and the Streamlit desk on 8501. They share one SQLite file. The API image is large because it installs the CPU PyTorch stack. First startup also downloads the WideResNet-50 weights (about 132 MB) into the torch cache volume.

```bash
cp .env.example .env
docker compose up --build
curl -s localhost:8000/health
curl -s -F file=@some.png localhost:8000/predict
```

Without Docker, from this repo:

```bash
pip install -r requirements.txt -r requirements-qc.txt
PYTHONPATH=src python -m uvicorn iad.qc.api:app --port 8000
PYTHONPATH=src python app.py
PYTHONPATH=src python -m streamlit run src/iad/qc/dashboard.py
```

`POST /predict` returns the raw score, the threshold, a defective flag, and a PNG heatmap (base64). The heatmap is scaled for display; the score is not. `GET /health` says whether a checkpoint is loaded.

The file `checkpoints/published/toothbrush.npz` is the memory bank from a fresh fit of the same config (seed 42, 1% coreset, layer2+layer3). Its decision threshold is the 99th percentile of the training image scores, **1.774**, which matches `results/toothbrush.json`. Scoring the 42 toothbrush test images with that file reproduces the benchmark image AUROC of 0.911, and the threshold flags 30 of 30 defects and 4 of 12 good images, the same split as the threshold table. It is a toothbrush model. Other categories need their own export (`python scripts/export_checkpoint.py --category bottle`) and are not in the checkpoint.

### Alerts

A defective score always appends a JSON line to `QC_ALERT_LOG` (default `data/qc/alerts.jsonl`). On top of that, set any of:

- `QC_WEBHOOK_URL` for a JSON POST of the event
- `QC_SLACK_WEBHOOK_URL` for a Slack incoming webhook (`{"text": "..."}`)
- `QC_ALERT_EMAIL_TO`, `QC_SMTP_HOST`, and `QC_SMTP_FROM` for email (optional `QC_SMTP_USER` / `QC_SMTP_PASSWORD`)

A channel that errors is recorded and the others still run. See `.env.example`.

### Savings calculator

`GET /savings` and the bottom of the dashboard multiply the **measured** mean PatchCore latency (40.6 ms/image, the mean of the 15 category timings) by numbers you type: images per shift, shifts per year, seconds a person spends per image, an hourly wage, and how often you still review a flag. The response is marked `not_a_measurement`. It is not a saving observed in a plant, and the default form values are examples, not data.

### Hugging Face demo

I did not publish a Space. That needs a Hugging Face account, which this environment does not have. The repo is ready for one: root `app.py` is the Gradio app, and `demo/README.md` has the Space front matter (`sdk: gradio`, `sdk_version: 5.9.1`, `app_file: app.py`). Create a Gradio Space from this repo, or push the repo and paste that front matter into the Space README. The Space will download WideResNet-50 on first boot and score with the toothbrush checkpoint. Set `QC_API_URL` if you would rather have the demo call an API you host.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_mvtec.py
python run.py --category bottle
python scripts/run_all.py          # all 15 categories; ablations on bottle and carpet
python -m unittest discover -s tests   # model tests; needs PyTorch
PYTHONPATH=src python -m pytest tests/test_api.py tests/test_alerts.py tests/test_savings.py tests/test_store.py tests/test_metrics.py
```

`requirements.txt` pins the CPU wheels of PyTorch 2.15. The download script pulls the official archive from a public Hugging Face mirror and checks the sha256 (`cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`). Images are written under `data/` and are gitignored. WideResNet-50 weights go to the torch cache, also not committed.

Config lives in `configs/default.yaml`. Useful overrides:

```bash
python run.py --category carpet --ablation
python run.py --category toothbrush --methods patchcore
python run.py --category bottle --coreset-ratio 0.1
```

## Layout

```
run.py                         one category of the benchmark
app.py                         Gradio entry, also the Hugging Face app file
docker-compose.yml             API, demo, dashboard
src/iad/qc/                    API, alerts, store, calculator, dashboard
checkpoints/published/         toothbrush PatchCore memory bank
scripts/export_checkpoint.py
demo/README.md                 Space front matter and deploy steps
.github/workflows/ci.yml       ruff + pytest, no dataset download
results/                       benchmark json
assets/                        figures, including the architecture diagram
```

## References

- Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger. MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019, and the IJCV 2021 extension. Dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad
- Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler. Towards Total Recall in Industrial Anomaly Detection (PatchCore). CVPR 2022. https://arxiv.org/abs/2106.08265

The code in this repository is MIT. MVTec AD is CC BY-NC-SA 4.0 and is not included.
