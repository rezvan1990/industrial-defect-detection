---
title: Industrial defect check
emoji: "🔎"
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# Hugging Face Space

This file is the Space card. Hugging Face reads the block above when this
directory is the root of a Space. I did not publish a Space from here,
because that needs a Hugging Face account.

## One-click, almost

1. On [huggingface.co/new-space](https://huggingface.co/new-space), create a **Gradio** Space.
2. Choose "from a GitHub repo" or upload this repository.
3. If the Space root is the whole repo, the settings are: SDK **Gradio**, app file **`app.py`**, and the dependencies in `requirements.txt` plus `requirements-qc.txt`. The front matter in this file is what you paste into the Space README if the UI does not pick it up.
4. The published checkpoint is `checkpoints/published/toothbrush.npz`. The Space still downloads ImageNet WideResNet-50 on first start (about 132 MB). That is the backbone, not a second training run.
5. The model was fit on MVTec **toothbrush** only. Upload a photo of that part. Other products will get a score, and it will not mean what the benchmark table says.

`QC_API_URL`, if set, makes the demo call the FastAPI service instead of loading the checkpoint itself.

There is no account wired up in this repository, so the Space is not already live.
