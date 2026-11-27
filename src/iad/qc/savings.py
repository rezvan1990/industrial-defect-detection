"""Parametric labor calculator.

The only measured input is the mean PatchCore latency recorded in
``results/summary.json``. Everything else is an assumption you type in.
Nothing returned here is a measured saving from a factory.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

DISCLAIMER = (
    "Parametric estimate, not a measurement. Machine time uses the mean "
    "PatchCore latency from the offline CPU benchmark. Inspector time, wages, "
    "volume, and the flag rate are inputs, not observations from a plant."
)


def load_measured_speed(summary_path: Path | None = None) -> dict:
    path = summary_path or (REPO_ROOT / "results" / "summary.json")
    payload = json.loads(path.read_text())
    rows = [row for row in payload["rows"] if row["method"] == "patchcore"]
    if not rows:
        raise ValueError(f"no patchcore rows in {path}")
    speeds = [float(row["ms_per_image"]) for row in rows]
    return {
        "source": str(path),
        "method": "patchcore",
        "n_categories": len(speeds),
        "mean_ms_per_image": sum(speeds) / len(speeds),
        "min_ms_per_image": min(speeds),
        "max_ms_per_image": max(speeds),
        "hardware_note": (
            "Mean of the per-category PatchCore timings in the benchmark "
            "(4-core Xeon, PyTorch 2.15 CPU, 224 px, 1% coreset)."
        ),
    }


def estimate_inspection_cost(
    *,
    images_per_shift: float,
    shifts_per_year: float,
    human_seconds_per_image: float,
    inspector_hourly_usd: float,
    assumed_flag_rate: float = 0.0,
    review_seconds_per_flag: float = 0.0,
    measured_ms_per_image: float | None = None,
    summary_path: Path | None = None,
) -> dict:
    """Multiply measured latency by the assumptions you pass in.

    ``assumed_flag_rate`` is your guess at how often a person still reviews
    a flagged image. It is not the MVTec defect rate and not a live rate.
    """
    if images_per_shift < 0 or shifts_per_year < 0:
        raise ValueError("volume cannot be negative")
    if human_seconds_per_image < 0 or review_seconds_per_flag < 0 or inspector_hourly_usd < 0:
        raise ValueError("time and wage cannot be negative")
    if not 0.0 <= assumed_flag_rate <= 1.0:
        raise ValueError("assumed_flag_rate must be between 0 and 1")

    measured = load_measured_speed(summary_path)
    ms = measured["mean_ms_per_image"] if measured_ms_per_image is None else float(measured_ms_per_image)
    machine_seconds = images_per_shift * ms / 1000.0
    human_seconds = images_per_shift * human_seconds_per_image
    review_seconds = images_per_shift * assumed_flag_rate * review_seconds_per_flag
    # The model only "saves" the look a person would have given every image,
    # after subtracting machine time and the review you still budget for flags.
    saved_seconds = human_seconds - machine_seconds - review_seconds
    saved_hours_year = saved_seconds * shifts_per_year / 3600.0
    return {
        "kind": "parametric_estimate",
        "not_a_measurement": True,
        "disclaimer": DISCLAIMER,
        "measured_ms_per_image": ms,
        "measured_speed": measured,
        "assumptions": {
            "images_per_shift": images_per_shift,
            "shifts_per_year": shifts_per_year,
            "human_seconds_per_image": human_seconds_per_image,
            "inspector_hourly_usd": inspector_hourly_usd,
            "assumed_flag_rate": assumed_flag_rate,
            "review_seconds_per_flag": review_seconds_per_flag,
        },
        "machine_seconds_per_shift": machine_seconds,
        "human_seconds_per_shift": human_seconds,
        "review_seconds_per_shift": review_seconds,
        "estimated_seconds_saved_per_shift": saved_seconds,
        "estimated_hours_saved_per_year": saved_hours_year,
        "estimated_labor_usd_per_year": saved_hours_year * inspector_hourly_usd,
    }
