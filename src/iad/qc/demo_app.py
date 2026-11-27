"""Gradio demo. Talks to the API when ``QC_API_URL`` is set, otherwise scores locally."""

from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image


def _predict_via_api(rgb: np.ndarray):
    import httpx

    buffer = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buffer, format="PNG")
    buffer.seek(0)
    url = os.environ["QC_API_URL"].rstrip("/") + "/predict"
    response = httpx.post(url, files={"file": ("upload.png", buffer.getvalue(), "image/png")}, timeout=120.0)
    response.raise_for_status()
    payload = response.json()
    heatmap = Image.open(io.BytesIO(base64.b64decode(payload["heatmap_png_base64"]))).convert("RGB")
    text = _format(payload)
    return text, heatmap


_LOCAL_DETECTOR = None


def _local_detector():
    global _LOCAL_DETECTOR
    if _LOCAL_DETECTOR is None:
        from iad.qc.detectors import load_detector

        _LOCAL_DETECTOR = load_detector()
    return _LOCAL_DETECTOR


def _predict_local(rgb: np.ndarray):
    from iad.qc.alerts import dispatch_alert
    from iad.qc.detectors import heatmap_png
    from iad.qc.store import InspectionStore

    detector = _local_detector()
    if not detector.ready:
        raise RuntimeError(detector.threshold_rule)
    inspection = detector.predict(rgb)
    defective = bool(inspection.score >= float(detector.threshold))
    channels: list[str] = []
    if defective:
        sent = dispatch_alert(
            {
                "category": detector.category,
                "filename": "gradio-upload",
                "score": inspection.score,
                "threshold": detector.threshold,
                "detector": detector.name,
                "latency_ms": inspection.latency_ms,
            }
        )
        channels = sent["channels"]
    store_path = os.environ.get("QC_DB_PATH", "data/qc/inspections.db")
    store = InspectionStore(store_path)
    png = heatmap_png(inspection.heatmap)
    store.add(
        category=detector.category,
        filename="gradio-upload",
        score=inspection.score,
        threshold=float(detector.threshold),
        defective=defective,
        latency_ms=inspection.latency_ms,
        detector=detector.name,
        alert_channels=channels,
        heatmap_png=png,
    )
    store.close()
    payload = {
        "category": detector.category,
        "detector": detector.name,
        "score": inspection.score,
        "threshold": detector.threshold,
        "threshold_rule": detector.threshold_rule,
        "defective": defective,
        "latency_ms": inspection.latency_ms,
        "alerts": {"channels": channels},
    }
    return _format(payload), Image.open(io.BytesIO(png)).convert("RGB")


def _format(payload: dict) -> str:
    verdict = "defect" if payload["defective"] else "ok"
    channels = ", ".join(payload.get("alerts", {}).get("channels") or []) or "none"
    return (
        f"{verdict}\n"
        f"category: {payload['category']}\n"
        f"detector: {payload['detector']}\n"
        f"score: {payload['score']:.4f}\n"
        f"threshold: {payload['threshold']:.4f} ({payload.get('threshold_rule', '')})\n"
        f"latency_ms: {payload['latency_ms']:.1f}\n"
        f"alerts: {channels}\n"
        "The heatmap is scaled for display. The score above is the raw model score."
    )


def predict(image):
    if image is None:
        raise ValueError("Upload an image first.")
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    if os.environ.get("QC_API_URL", "").strip():
        return _predict_via_api(rgb)
    return _predict_local(rgb)


def build_demo():
    import gradio as gr

    note = (
        "The published checkpoint is the toothbrush PatchCore memory bank "
        "from this repo (1% coreset, seed 42). Scores are for that part, "
        "not a general defect detector. A missing checkpoint leaves the "
        "button with an error instead of a fake heatmap."
    )
    with gr.Blocks(title="Industrial defect check") as demo:
        gr.Markdown("# Industrial defect check\n\n" + note)
        with gr.Row():
            incoming = gr.Image(type="pil", label="Part photo")
            outgoing = gr.Image(type="pil", label="Anomaly heatmap")
        report = gr.Textbox(label="Result", lines=8)
        button = gr.Button("Score image")
        button.click(predict, inputs=incoming, outputs=[report, outgoing])
    return demo
