"""FastAPI inspection service.

``GET /health`` reports whether a real checkpoint is loaded.
``POST /predict`` scores one image and, when the score crosses the
threshold, writes an alert. ``GET /savings`` is the parametric calculator.
"""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from iad.qc.alerts import dispatch_alert
from iad.qc.detectors import heatmap_png, load_detector
from iad.qc.savings import estimate_inspection_cost
from iad.qc.store import InspectionStore

MAX_BYTES = 12 * 1024 * 1024


def create_app() -> FastAPI:
    app = FastAPI(title="Industrial defect inspection", version="0.1.0")
    detector = load_detector()
    store = InspectionStore(os.environ.get("QC_DB_PATH", "data/qc/inspections.db"))
    app.state.detector = detector
    app.state.store = store

    @app.get("/health")
    def health() -> dict:
        ready = bool(detector.ready)
        return {
            "status": "ok" if ready else "degraded",
            "detector": detector.name,
            "category": detector.category,
            "threshold": detector.threshold,
            "threshold_rule": detector.threshold_rule,
        }

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        category: str | None = Query(default=None),
    ) -> dict:
        if not detector.ready:
            raise HTTPException(status_code=503, detail=detector.threshold_rule)
        if category and detector.category and category != detector.category:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This server is loaded for {detector.category!r}, "
                    f"not {category!r}. Export another checkpoint to change it."
                ),
            )
        raw = await file.read()
        if len(raw) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="image is larger than 12 MB")
        try:
            with Image.open(io.BytesIO(raw)) as handle:
                rgb = np.asarray(handle.convert("RGB"))
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="could not read that file as an image") from exc

        started = time.perf_counter()
        try:
            inspection = detector.predict(rgb)
        except Exception as exc:  # noqa: BLE001 — return a client error instead of a stack trace
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        defective = bool(inspection.score >= float(detector.threshold))
        png = heatmap_png(inspection.heatmap)
        channels: list[str] = []
        errors: dict[str, str] = {}
        if defective:
            result = dispatch_alert(
                {
                    "category": detector.category,
                    "filename": file.filename or "",
                    "score": inspection.score,
                    "threshold": detector.threshold,
                    "detector": detector.name,
                    "latency_ms": latency_ms,
                }
            )
            channels = result["channels"]
            errors = result["errors"]
        store.add(
            category=detector.category,
            filename=file.filename or "",
            score=inspection.score,
            threshold=float(detector.threshold),
            defective=defective,
            latency_ms=latency_ms,
            detector=detector.name,
            alert_channels=channels,
            heatmap_png=png,
        )
        return {
            "category": detector.category,
            "detector": detector.name,
            "filename": file.filename or "",
            "score": inspection.score,
            "threshold": detector.threshold,
            "threshold_rule": detector.threshold_rule,
            "defective": defective,
            "latency_ms": latency_ms,
            "model_latency_ms": inspection.latency_ms,
            "heatmap_png_base64": base64.b64encode(png).decode("ascii"),
            "alerts": {"channels": channels, "errors": errors},
        }

    @app.get("/savings")
    def savings(
        images_per_shift: float,
        shifts_per_year: float,
        human_seconds_per_image: float,
        inspector_hourly_usd: float,
        assumed_flag_rate: float = 0.0,
        review_seconds_per_flag: float = 0.0,
    ) -> dict:
        summary = os.environ.get("QC_SUMMARY_PATH")
        try:
            return estimate_inspection_cost(
                images_per_shift=images_per_shift,
                shifts_per_year=shifts_per_year,
                human_seconds_per_image=human_seconds_per_image,
                inspector_hourly_usd=inspector_hourly_usd,
                assumed_flag_rate=assumed_flag_rate,
                review_seconds_per_flag=review_seconds_per_flag,
                summary_path=Path(summary) if summary else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/inspections")
    def inspections(limit: int = 50) -> dict:
        return {"summary": store.summary(), "recent": store.recent(limit=limit)}

    return app


app = create_app()
