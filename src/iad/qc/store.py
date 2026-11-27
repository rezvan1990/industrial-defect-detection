"""SQLite log of inspections. Live counts only; nothing is seeded."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    filename TEXT,
    score REAL NOT NULL,
    threshold REAL NOT NULL,
    defective INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    detector TEXT NOT NULL,
    alert_channels TEXT NOT NULL,
    heatmap_png BLOB
)
"""


class InspectionStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def add(
        self,
        *,
        category: str,
        filename: str,
        score: float,
        threshold: float,
        defective: bool,
        latency_ms: float,
        detector: str,
        alert_channels: list[str],
        heatmap_png: bytes | None = None,
    ) -> int:
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO inspections (
                    created_at, category, filename, score, threshold, defective,
                    latency_ms, detector, alert_channels, heatmap_png
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created,
                    category,
                    filename,
                    float(score),
                    float(threshold),
                    1 if defective else 0,
                    float(latency_ms),
                    detector,
                    ",".join(alert_channels),
                    heatmap_png,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, created_at, category, filename, score, threshold,
                       defective, latency_ms, detector, alert_channels
                FROM inspections
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def heatmap(self, inspection_id: int) -> bytes | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT heatmap_png FROM inspections WHERE id = ?",
                (int(inspection_id),),
            ).fetchone()
        if row is None or row["heatmap_png"] is None:
            return None
        return bytes(row["heatmap_png"])

    def summary(self) -> dict:
        with self._lock:
            totals = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(defective), 0) AS bad FROM inspections"
            ).fetchone()
            groups = self._conn.execute(
                """
                SELECT category, COUNT(*) AS n, COALESCE(SUM(defective), 0) AS bad
                FROM inspections
                GROUP BY category
                ORDER BY category
                """
            ).fetchall()
        total = int(totals["n"])
        bad = int(totals["bad"])
        by_category = []
        for group in groups:
            n = int(group["n"])
            defects = int(group["bad"])
            by_category.append(
                {
                    "category": group["category"],
                    "inspected": n,
                    "defective": defects,
                    "defect_rate": (defects / n) if n else 0.0,
                }
            )
        return {
            "inspected": total,
            "defective": bad,
            "defect_rate": (bad / total) if total else 0.0,
            "by_category": by_category,
        }

    def close(self) -> None:
        self._conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["defective"] = bool(item["defective"])
    return item
