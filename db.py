"""SQLite persistence for prediction history and CSV export."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "predictions.db"


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                model_mode TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                latency_ms REAL NOT NULL,
                top5_json TEXT NOT NULL,
                preview_data_url TEXT
            )
            """
        )
        conn.commit()


def save_prediction(
    source: str,
    model_mode: str,
    predicted_label: str,
    confidence: float,
    latency_ms: float,
    top5: List[Dict],
    preview_data_url: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict:
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions
                (created_at, source, model_mode, predicted_label, confidence, latency_ms, top5_json, preview_data_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source,
                model_mode,
                predicted_label,
                float(confidence),
                float(latency_ms),
                json.dumps(top5),
                preview_data_url,
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid)
    return {
        "id": row_id,
        "created_at": created_at,
        "source": source,
        "model_mode": model_mode,
        "predicted_label": predicted_label,
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
        "top5": top5,
        "preview_data_url": preview_data_url,
    }


def list_predictions(
    limit: int = 100,
    model_mode: Optional[str] = None,
    source: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict]:
    query = "SELECT * FROM predictions"
    clauses = []
    params: list = []
    if model_mode and model_mode != "all":
        clauses.append("model_mode = ?")
        params.append(model_mode)
    if source and source != "all":
        clauses.append("source = ?")
        params.append(source)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(limit, 500)))

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    results = []
    for r in rows:
        results.append({
            "id": int(r["id"]),
            "created_at": r["created_at"],
            "source": r["source"],
            "model_mode": r["model_mode"],
            "predicted_label": r["predicted_label"],
            "confidence": float(r["confidence"]),
            "latency_ms": float(r["latency_ms"]),
            "top5": json.loads(r["top5_json"]),
            "preview_data_url": r["preview_data_url"],
        })
    return results


def delete_prediction(row_id: int, db_path: Path = DB_PATH) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (row_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_predictions(db_path: Path = DB_PATH) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return cur.rowcount


def count_predictions(db_path: Path = DB_PATH) -> int:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
        return int(row["cnt"]) if row else 0
