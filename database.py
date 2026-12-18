"""SQLite persistence layer for waste classification logs and smart bin tracking."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "waste_logs.db"

BLUE_BIN = "Blue Bin (Dry Recyclable)"
RED_BIN = "Red Bin (Non-Recyclable / Reject)"
BIN_TYPES: tuple[str, ...] = (BLUE_BIN, RED_BIN)

BIN_CAPACITY = 10
ALERT_THRESHOLD_PERCENT = 80.0


@contextmanager
def _get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection and close it on exit."""
    resolved_path = Path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create the waste_logs table and apply lightweight column migrations."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS waste_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                waste_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                bin_type TEXT NOT NULL,
                is_emptied INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        # Ensure databases created without is_emptied still support bin reset cycles.
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(waste_logs)").fetchall()
        }
        if "is_emptied" not in existing_cols:
            conn.execute(
                "ALTER TABLE waste_logs ADD COLUMN is_emptied INTEGER NOT NULL DEFAULT 0"
            )


def log_scan(
    waste_class: str,
    confidence: float,
    bin_type: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a classified waste scan into SQLite and return the new row ID."""
    init_db(db_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    normalized_class = waste_class.strip().lower()
    clamped_confidence = round(max(0.0, min(float(confidence), 1.0)), 4)

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO waste_logs (timestamp, waste_class, confidence, bin_type, is_emptied)
            VALUES (?, ?, ?, ?, 0)
            """,
            (timestamp, normalized_class, clamped_confidence, bin_type),
        )
        return int(cursor.lastrowid)


def get_recent_logs(
    limit: int = 50,
    active_only: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent waste scan records ordered newest first."""
    init_db(db_path)
    where_clause = "WHERE is_emptied = 0" if active_only else ""
    query = f"""
        SELECT id, timestamp, waste_class, confidence, bin_type, is_emptied
        FROM waste_logs
        {where_clause}
        ORDER BY id DESC
        LIMIT ?
    """
    with _get_connection(db_path) as conn:
        rows = conn.execute(query, (max(1, int(limit)),)).fetchall()
        return [dict(row) for row in rows]


def get_category_counts(
    active_only: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Return item counts grouped by waste_class."""
    init_db(db_path)
    where_clause = "WHERE is_emptied = 0" if active_only else ""
    query = f"""
        SELECT waste_class, COUNT(*) AS item_count
        FROM waste_logs
        {where_clause}
        GROUP BY waste_class
    """
    with _get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return {str(row["waste_class"]): int(row["item_count"]) for row in rows}


def get_bin_fill_levels(
    capacity: int = BIN_CAPACITY,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, dict[str, Any]]:
    """Compute active fill count, capacity percentage, and dispatch status per bin."""
    init_db(db_path)
    safe_capacity = max(1, int(capacity))

    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT bin_type, COUNT(*) AS item_count
            FROM waste_logs
            WHERE is_emptied = 0
            GROUP BY bin_type
            """
        ).fetchall()

    counts_by_bin = {str(row["bin_type"]): int(row["item_count"]) for row in rows}
    fill_status: dict[str, dict[str, Any]] = {}

    for bin_name in BIN_TYPES:
        count = counts_by_bin.get(bin_name, 0)
        raw_percentage = (count / safe_capacity) * 100.0
        fill_status[bin_name] = {
            "count": count,
            "capacity": safe_capacity,
            "raw_percentage": round(raw_percentage, 1),
            "percentage": round(min(raw_percentage, 100.0), 1),
            "needs_dispatch": raw_percentage >= ALERT_THRESHOLD_PERCENT,
            "is_full": count >= safe_capacity,
        }

    return fill_status


def get_summary_stats(
    capacity: int = BIN_CAPACITY,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Return aggregated KPI metrics across active bin state and total history."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN is_emptied = 0 THEN 1 ELSE 0 END), 0) AS active_items,
                COALESCE(SUM(CASE WHEN bin_type = ? THEN 1 ELSE 0 END), 0) AS recyclable_total
            FROM waste_logs
            """,
            (BLUE_BIN,),
        ).fetchone()

    total_scans = int(row["total_scans"])
    active_items = int(row["active_items"])
    recyclable_total = int(row["recyclable_total"])
    recyclability_rate = (
        round((recyclable_total / total_scans) * 100.0, 1) if total_scans > 0 else 0.0
    )

    return {
        "total_scans": total_scans,
        "active_items": active_items,
        "recyclable_total": recyclable_total,
        "recyclability_rate": recyclability_rate,
        "bins": get_bin_fill_levels(capacity=capacity, db_path=db_path),
    }


def empty_bins(
    bin_type: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Mark active items in bins as collected, resetting bin fill levels to 0%."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        if bin_type is not None:
            cursor = conn.execute(
                "UPDATE waste_logs SET is_emptied = 1 WHERE is_emptied = 0 AND bin_type = ?",
                (bin_type,),
            )
        else:
            cursor = conn.execute(
                "UPDATE waste_logs SET is_emptied = 1 WHERE is_emptied = 0"
            )
        return int(cursor.rowcount)


def clear_all_logs(db_path: str | Path = DEFAULT_DB_PATH) -> int:
    """Permanently remove all scan rows from waste_logs."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM waste_logs")
        return int(cursor.rowcount)
