"""QC admin view: live inspections, alerts, and the savings calculator.

Live counts start at zero. The benchmark table is the offline CPU run,
labeled as such. The calculator is a parametric estimate.
"""

from __future__ import annotations

import os
from pathlib import Path

from iad.qc.alerts import read_recent_alerts
from iad.qc.savings import DISCLAIMER, estimate_inspection_cost, load_measured_speed
from iad.qc.store import InspectionStore


def _store() -> InspectionStore | None:
    path = Path(os.environ.get("QC_DB_PATH", "data/qc/inspections.db"))
    if not path.is_file():
        return None
    return InspectionStore(path)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Inspection desk", layout="wide")
    st.title("Inspection desk")
    st.caption("Counts below are parts that have been through this API. They are not the MVTec test set.")

    store = _store()
    summary = store.summary() if store is not None else {
        "inspected": 0,
        "defective": 0,
        "defect_rate": 0.0,
        "by_category": [],
    }
    left, middle, right = st.columns(3)
    left.metric("Inspected", summary["inspected"])
    middle.metric("Flagged defective", summary["defective"])
    right.metric("Defect rate", f"{summary['defect_rate']:.1%}" if summary["inspected"] else "—")

    st.subheader("Defect rate by category")
    if summary["by_category"]:
        st.dataframe(
            [
                {
                    "category": row["category"],
                    "inspected": row["inspected"],
                    "defective": row["defective"],
                    "defect rate": f"{row['defect_rate']:.1%}",
                }
                for row in summary["by_category"]
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No parts yet. POST an image to /predict and this table fills in.")

    st.subheader("Recent inspections")
    recent = store.recent(30) if store is not None else []
    if recent:
        st.dataframe(
            [
                {
                    "id": row["id"],
                    "time_utc": row["created_at"],
                    "category": row["category"],
                    "file": row["filename"],
                    "score": round(row["score"], 4),
                    "threshold": round(row["threshold"], 4),
                    "defective": row["defective"],
                    "latency_ms": round(row["latency_ms"], 1),
                    "alerts": row["alert_channels"],
                }
                for row in recent
            ],
            hide_index=True,
            use_container_width=True,
        )
        choice = st.selectbox(
            "Heatmap for inspection",
            options=[row["id"] for row in recent],
            format_func=lambda item: f"#{item}",
        )
        png = store.heatmap(int(choice)) if store is not None else None
        if png:
            st.image(png, caption=f"Display-scaled heatmap for #{choice}")
    else:
        st.write("Nothing inspected yet.")

    st.subheader("Recent alerts")
    alerts = read_recent_alerts(limit=20)
    if alerts:
        st.dataframe(
            [
                {
                    "category": item["event"].get("category"),
                    "score": item["event"].get("score"),
                    "file": item["event"].get("filename"),
                    "channels": ", ".join(item.get("channels") or []),
                    "errors": item.get("errors") or "",
                }
                for item in reversed(alerts)
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.write("No alerts written to the log yet.")

    st.subheader("Offline benchmark")
    st.caption(
        "These AUROCs are from the recorded CPU run in results/summary.json. "
        "They are not live defect rates."
    )
    speed = load_measured_speed()
    st.write(
        f"Measured PatchCore latency, mean of {speed['n_categories']} categories: "
        f"**{speed['mean_ms_per_image']:.1f} ms/image** "
        f"(range {speed['min_ms_per_image']:.1f}–{speed['max_ms_per_image']:.1f}). "
        f"{speed['hardware_note']}"
    )

    st.subheader("Cost and time calculator")
    st.warning(DISCLAIMER)
    col1, col2, col3 = st.columns(3)
    images = col1.number_input("Images per shift (assumption)", min_value=0.0, value=1000.0, step=100.0)
    shifts = col2.number_input("Shifts per year (assumption)", min_value=0.0, value=250.0, step=10.0)
    human_s = col3.number_input("Seconds a person spends per image (assumption)", min_value=0.0, value=8.0, step=1.0)
    col4, col5, col6 = st.columns(3)
    wage = col4.number_input("Inspector hourly cost, USD (assumption)", min_value=0.0, value=25.0, step=1.0)
    flag_rate = col5.number_input("Assumed fraction still reviewed (0–1)", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
    review_s = col6.number_input("Seconds to review one flag (assumption)", min_value=0.0, value=30.0, step=5.0)
    estimate = estimate_inspection_cost(
        images_per_shift=float(images),
        shifts_per_year=float(shifts),
        human_seconds_per_image=float(human_s),
        inspector_hourly_usd=float(wage),
        assumed_flag_rate=float(flag_rate),
        review_seconds_per_flag=float(review_s),
    )
    st.write("Estimate for the assumptions above. Change the inputs; the latency stays the measured one.")
    a, b, c = st.columns(3)
    a.metric("Machine seconds / shift", f"{estimate['machine_seconds_per_shift']:.1f}")
    b.metric("Estimated hours saved / year", f"{estimate['estimated_hours_saved_per_year']:.1f}")
    c.metric("Estimated labor USD / year", f"{estimate['estimated_labor_usd_per_year']:.0f}")
    st.caption(estimate["disclaimer"])


if __name__ == "__main__":
    main()
