"""API tests use the fake detector. They do not download weights or MVTec."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QC_DETECTOR", "fake")

from fastapi.testclient import TestClient

from iad.qc.api import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QC_DETECTOR", "fake")
    monkeypatch.setenv("QC_DB_PATH", str(tmp_path / "inspections.db"))
    monkeypatch.setenv("QC_ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.delenv("QC_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_ALERT_EMAIL_TO", raising=False)
    return TestClient(create_app())


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_the_fake_detector(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["detector"] == "fake"
    assert body["threshold"] == 0.5


def test_predict_returns_score_and_a_png_heatmap(client: TestClient):
    response = client.post(
        "/predict",
        files={"file": ("dark.png", _png((10, 10, 10)), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["defective"] is False
    assert body["score"] < 0.5
    assert body["alerts"]["channels"] == []
    png = base64.b64decode(body["heatmap_png_base64"])
    with Image.open(io.BytesIO(png)) as handle:
        assert handle.format == "PNG"
        assert handle.size == (32, 32)


def test_a_bright_image_is_defective_and_is_logged(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("QC_WEBHOOK_URL", "")
    response = client.post(
        "/predict",
        files={"file": ("bright.png", _png((250, 0, 0)), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["defective"] is True
    assert "log" in body["alerts"]["channels"]
    log = (tmp_path / "alerts.jsonl").read_text()
    assert "bright.png" in log
    listed = client.get("/inspections")
    assert listed.json()["summary"]["defective"] == 1


def test_unknown_category_is_rejected(client: TestClient):
    response = client.post(
        "/predict?category=bottle",
        files={"file": ("x.png", _png((0, 0, 0)), "image/png")},
    )
    assert response.status_code == 409


def test_garbage_upload_is_400(client: TestClient):
    response = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_savings_is_labeled_as_an_estimate(client: TestClient):
    response = client.get(
        "/savings",
        params={
            "images_per_shift": 1000,
            "shifts_per_year": 250,
            "human_seconds_per_image": 10,
            "inspector_hourly_usd": 20,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["not_a_measurement"] is True
    assert "not a measurement" in body["disclaimer"].lower()
    assert body["machine_seconds_per_shift"] == pytest.approx(1000 * body["measured_ms_per_image"] / 1000.0)
