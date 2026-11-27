"""Inspection log on a temporary database. No seeded rows."""

from __future__ import annotations

from pathlib import Path

from iad.qc.store import InspectionStore


def test_summary_starts_empty_and_groups_by_category(tmp_path: Path):
    store = InspectionStore(tmp_path / "qc.db")
    assert store.summary() == {
        "inspected": 0,
        "defective": 0,
        "defect_rate": 0.0,
        "by_category": [],
    }
    store.add(
        category="toothbrush",
        filename="a.png",
        score=1.2,
        threshold=1.7,
        defective=False,
        latency_ms=30.0,
        detector="patchcore",
        alert_channels=[],
        heatmap_png=b"png-a",
    )
    bad_id = store.add(
        category="toothbrush",
        filename="b.png",
        score=2.4,
        threshold=1.7,
        defective=True,
        latency_ms=31.0,
        detector="patchcore",
        alert_channels=["log"],
        heatmap_png=b"png-b",
    )
    summary = store.summary()
    assert summary["inspected"] == 2
    assert summary["defective"] == 1
    assert summary["defect_rate"] == 0.5
    assert summary["by_category"] == [
        {"category": "toothbrush", "inspected": 2, "defective": 1, "defect_rate": 0.5}
    ]
    recent = store.recent()
    assert recent[0]["filename"] == "b.png"
    assert recent[0]["defective"] is True
    assert store.heatmap(bad_id) == b"png-b"
    store.close()
