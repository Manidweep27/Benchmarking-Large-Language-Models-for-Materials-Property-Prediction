"""Lightweight SQLite store for demo prediction history and team testing logs."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "history.db"


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source_mode TEXT NOT NULL,
            formula TEXT NOT NULL,
            property TEXT NOT NULL,
            property_name TEXT NOT NULL,
            unit TEXT NOT NULL,
            ensemble_value REAL,
            ensemble_label TEXT,
            known_value REAL,
            known_split TEXT,
            predictions_json TEXT NOT NULL
        )
        """
    )
    return con


def log_prediction(result: dict) -> None:
    """Persist a single prediction result for the team test log."""
    if not result or result.get("status") != "success":
        return
    ens = result.get("ensemble_prediction") or {}
    known = result.get("known") or {}
    with _connect() as con:
        con.execute(
            """
            INSERT INTO prediction_history (
                created_at, source_mode, formula, property, property_name,
                unit, ensemble_value, ensemble_label, known_value, known_split, predictions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                result.get("source_mode", "API"),
                result.get("formula", ""),
                result.get("property", ""),
                result.get("property_name", ""),
                result.get("unit", ""),
                ens.get("final_value"),
                ens.get("label"),
                known.get("value"),
                known.get("split"),
                json.dumps(result.get("predictions", {})),
            ),
        )


def list_history(limit: int = 30) -> list[dict]:
    """Return recent prediction runs, newest first."""
    with _connect() as con:
        rows = con.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for r in rows:
        item = dict(r)
        item["predictions"] = json.loads(item.pop("predictions_json", "{}"))
        items.append(item)
    return items


def clear_history() -> None:
    """Remove all stored demo history entries."""
    with _connect() as con:
        con.execute("DELETE FROM prediction_history")
