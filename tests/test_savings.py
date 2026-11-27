"""The calculator must use the recorded latency and label itself as an estimate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iad.qc.savings import estimate_inspection_cost, load_measured_speed

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.json"


def test_measured_speed_is_the_mean_of_the_benchmark_rows():
    payload = json.loads(SUMMARY.read_text())
    rows = [row["ms_per_image"] for row in payload["rows"] if row["method"] == "patchcore"]
    speed = load_measured_speed(SUMMARY)
    assert speed["n_categories"] == 15
    assert len(rows) == 15
    assert speed["mean_ms_per_image"] == pytest.approx(sum(rows) / len(rows))


def test_estimate_math_and_disclaimer():
    estimate = estimate_inspection_cost(
        images_per_shift=100,
        shifts_per_year=200,
        human_seconds_per_image=5,
        inspector_hourly_usd=30,
        assumed_flag_rate=0.1,
        review_seconds_per_flag=20,
        measured_ms_per_image=40.0,
        summary_path=SUMMARY,
    )
    assert estimate["not_a_measurement"] is True
    assert "Parametric estimate" in estimate["disclaimer"]
    assert estimate["machine_seconds_per_shift"] == pytest.approx(4.0)
    assert estimate["human_seconds_per_shift"] == pytest.approx(500.0)
    assert estimate["review_seconds_per_shift"] == pytest.approx(200.0)
    # 500 - 4 - 200 = 296 seconds per shift, * 200 shifts / 3600 hours.
    assert estimate["estimated_seconds_saved_per_shift"] == pytest.approx(296.0)
    assert estimate["estimated_hours_saved_per_year"] == pytest.approx(296.0 * 200 / 3600.0)
    assert estimate["estimated_labor_usd_per_year"] == pytest.approx(
        estimate["estimated_hours_saved_per_year"] * 30
    )


def test_bad_flag_rate_is_rejected():
    with pytest.raises(ValueError):
        estimate_inspection_cost(
            images_per_shift=1,
            shifts_per_year=1,
            human_seconds_per_image=1,
            inspector_hourly_usd=1,
            assumed_flag_rate=1.5,
            summary_path=SUMMARY,
        )
