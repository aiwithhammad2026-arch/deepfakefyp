"""SQLite database access for detection history.

No UI code in this module. All data shown in the UI must come from here (real data).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import ensure_runtime_dirs, get_settings

logger = logging.getLogger(__name__)


def _safe_filename(filename: Any) -> str:
    """Store only the base filename (never a full host path)."""
    name = Path(str(filename or "").replace("\\", "/")).name.strip()
    return name or "unknown"


SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    media_type TEXT NOT NULL,          -- image | video
    filename TEXT NOT NULL,
    label TEXT NOT NULL,                -- Real | Fake | Unavailable
    confidence REAL,                    -- 0-100 or NULL
    score_fake REAL,                    -- 0-1 or NULL
    model_name TEXT,
    message TEXT,
    explanation TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_detections_created_at ON detections(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_detections_label ON detections(label);
CREATE INDEX IF NOT EXISTS idx_detections_media_type ON detections(media_type);
"""


def _connect() -> sqlite3.Connection:
    ensure_runtime_dirs()
    settings = get_settings()
    db_path = Path(settings.db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _db():
    """Open a connection, commit on success, roll back on error, ALWAYS close.

    (sqlite3's own `with conn:` only commits; it never closes the connection,
    which leaked file handles and locked data/detections.db on Windows.)
    """
    try:
        conn = _connect()
    except Exception:
        logger.exception("Could not open SQLite database")
        raise
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        logger.exception("SQLite transaction failed; rolled back")
        raise
    finally:
        conn.close()


def _like(term: str) -> str:
    """Escape LIKE wildcards so searching for '_' or '%' matches literally."""
    t = term.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{t}%"


def init_db() -> None:
    with _db() as conn:
        conn.executescript(SCHEMA)
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(detections)").fetchall()}
        if "explanation" not in cols:
            conn.execute("ALTER TABLE detections ADD COLUMN explanation TEXT")
        conn.commit()


def insert_detection(record: dict[str, Any]) -> int:
    """Insert a detection record and return its id."""
    init_db()
    created_at = record.get("created_at") or datetime.now(timezone.utc).isoformat()
    meta = record.get("meta") or {}
    if not isinstance(meta, dict):
        meta = {"value": meta}
    try:
        meta_json = json.dumps(meta, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        logger.warning("Detection metadata was not JSON-serialisable; storing string form")
        meta_json = json.dumps({"value": str(meta)}, ensure_ascii=False)
    with _db() as conn:
        cur = conn.execute(
            """
            INSERT INTO detections (created_at, media_type, filename, label, confidence, score_fake, model_name, message, explanation, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                str(record.get("media_type", "image")).lower(),
                _safe_filename(record.get("filename", "unknown")),
                str(record.get("label", "Unavailable")),
                record.get("confidence"),
                record.get("score_fake"),
                record.get("model_name"),
                record.get("message"),
                record.get("explanation"),
                meta_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_explanation(det_id: int, explanation: str) -> bool:
    """Persist a generated Gemini explanation onto an existing detection record."""
    init_db()
    with _db() as conn:
        cur = conn.execute(
            "UPDATE detections SET explanation = ? WHERE id = ?",
            (explanation, det_id),
        )
        conn.commit()
        return cur.rowcount > 0


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    meta_raw = d.pop("meta_json", None)
    try:
        d["meta"] = json.loads(meta_raw) if meta_raw else {}
    except json.JSONDecodeError:
        d["meta"] = {"_parse_error": True}
    return d


def list_detections(
    *,
    limit: int = 50,
    offset: int = 0,
    media_type: str | None = None,
    label: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    init_db()
    where = []
    params: list[Any] = []
    if media_type and media_type != "All":
        where.append("media_type = ?")
        params.append(media_type.lower())
    if label and label != "All":
        where.append("label = ?")
        params.append(label)
    if search:
        where.append("filename LIKE ? ESCAPE '\\'")
        params.append(_like(search))

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    sql = f"""
        SELECT id, created_at, media_type, filename, label, confidence, score_fake, model_name, message, explanation, meta_json
        FROM detections
        {where_sql}
        ORDER BY datetime(created_at) DESC, id DESC
        LIMIT ? OFFSET ?
    """
    params.extend([limit, offset])
    with _db() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_detections(*, media_type: str | None = None, label: str | None = None, search: str | None = None) -> int:
    init_db()
    where = []
    params: list[Any] = []
    if media_type and media_type != "All":
        where.append("media_type = ?")
        params.append(media_type.lower())
    if label and label != "All":
        where.append("label = ?")
        params.append(label)
    if search:
        where.append("filename LIKE ? ESCAPE '\\'")
        params.append(_like(search))
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    with _db() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS n FROM detections {where_sql}", params).fetchone()
    return int(row["n"] if row else 0)


def get_detection(det_id: int) -> dict[str, Any] | None:
    init_db()
    with _db() as conn:
        row = conn.execute(
            """
            SELECT id, created_at, media_type, filename, label, confidence, score_fake, model_name, message, explanation, meta_json
            FROM detections WHERE id = ?
            """,
            (det_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_detection(det_id: int) -> bool:
    init_db()
    with _db() as conn:
        cur = conn.execute("DELETE FROM detections WHERE id = ?", (det_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_all_detections() -> int:
    init_db()
    with _db() as conn:
        cur = conn.execute("DELETE FROM detections")
        conn.commit()
        return int(cur.rowcount or 0)


def get_stats() -> dict[str, Any]:
    """Return real aggregate stats from the DB. Empty DB => zeros/None, not fake numbers."""
    init_db()
    with _db() as conn:
        total = conn.execute("SELECT COUNT(*) AS n FROM detections").fetchone()["n"]
        by_label = {
            row["label"]: row["n"]
            for row in conn.execute("SELECT label, COUNT(*) AS n FROM detections GROUP BY label").fetchall()
        }
        by_type = {
            row["media_type"]: row["n"]
            for row in conn.execute("SELECT media_type, COUNT(*) AS n FROM detections GROUP BY media_type").fetchall()
        }
        avg_conf = conn.execute(
            "SELECT AVG(confidence) AS v FROM detections WHERE confidence IS NOT NULL"
        ).fetchone()["v"]
        last = conn.execute(
            "SELECT created_at FROM detections ORDER BY datetime(created_at) DESC, id DESC LIMIT 1"
        ).fetchone()
    return {
        "total": int(total or 0),
        "real": int(by_label.get("Real", 0)),
        "fake": int(by_label.get("Fake", 0)),
        "unavailable": int(by_label.get("Unavailable", 0)),
        "by_type": {k: int(v) for k, v in by_type.items()},
        "avg_confidence": float(avg_conf) if avg_conf is not None else None,
        "last_analysis_at": last["created_at"] if last else None,
    }
