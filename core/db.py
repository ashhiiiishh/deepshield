"""SQLite schema and data-access helpers.

Design rules:
- Every query is parameterized.
- Every call opens its own short-lived connection (Streamlit-safe).
- Timestamps are UTC ISO-8601 strings.
- No Streamlit import: this module is usable from the CLI and tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from deepshield.config import DB_PATH, VERDICTS, ensure_dirs
from deepshield.core.errors import UserExistsError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_active     INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at    TEXT NOT NULL,
    last_login    TEXT
);

CREATE TABLE IF NOT EXISTS scans (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER REFERENCES users(id) ON DELETE SET NULL,
    filename       TEXT NOT NULL,
    media_type     TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
    verdict        TEXT NOT NULL,
    confidence     REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    model_used     TEXT NOT NULL,
    device         TEXT NOT NULL,
    processing_ms  REAL NOT NULL CHECK (processing_ms >= 0.0),
    file_sha256    TEXT,
    file_size      INTEGER,
    metadata_json  TEXT,
    evidence_json  TEXT,
    per_frame_json TEXT,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scans_user_created
    ON scans(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scans_verdict
    ON scans(verdict);

CREATE TABLE IF NOT EXISTS eval_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    model       TEXT NOT NULL,
    split       TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    source_path TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE (run_id, model, split)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER REFERENCES users(id) ON DELETE SET NULL,
    action     TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at DESC);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection with foreign keys and busy timeout."""
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create the schema if needed and return the database path."""
    ensure_dirs()
    path = Path(db_path) if db_path else DB_PATH
    with connect(path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )
    logger.info("SQLite ready at %s", path)
    return path


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def create_user(
    username: str,
    password_hash: str,
    role: str = "user",
    db_path: Path | str | None = None,
) -> int:
    """Insert a user and return the new id. Raises ``UserExistsError``."""
    if role not in {"user", "admin"}:
        raise ValueError(f"Invalid role: {role}")
    try:
        with connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO users(username, password_hash, role, created_at) "
                "VALUES (?, ?, ?, ?)",
                (username, password_hash, role, _now()),
            )
            user_id = int(cursor.lastrowid or 0)
    except sqlite3.IntegrityError as exc:
        raise UserExistsError(f"Username already exists: {username}") from exc
    logger.info("Created user %s (role=%s)", username, role)
    return user_id


def get_user_by_username(
    username: str, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return _row_to_dict(row)


def get_user_by_id(user_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_dict(row)


def list_users(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at, last_login "
            "FROM users ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def count_users(db_path: Path | str | None = None) -> int:
    with connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
    return int(row["n"]) if row else 0


def update_last_login(user_id: int, db_path: Path | str | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (_now(), user_id))


def set_user_role(user_id: int, role: str, db_path: Path | str | None = None) -> None:
    if role not in {"user", "admin"}:
        raise ValueError(f"Invalid role: {role}")
    with connect(db_path) as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def set_user_active(user_id: int, active: bool, db_path: Path | str | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(active), user_id))


def update_password_hash(
    user_id: int, password_hash: str, db_path: Path | str | None = None
) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------
def record_scan(
    *,
    user_id: int | None,
    filename: str,
    media_type: str,
    verdict: str,
    confidence: float,
    model_used: str,
    device: str,
    processing_ms: float,
    file_sha256: str | None = None,
    file_size: int | None = None,
    metadata: Any = None,
    evidence: Any = None,
    per_frame: Any = None,
    db_path: Path | str | None = None,
) -> int:
    """Persist one scan and return its id."""
    if media_type not in {"image", "video"}:
        raise ValueError(f"Invalid media_type: {media_type}")
    if verdict not in VERDICTS:
        raise ValueError(f"Invalid verdict: {verdict}")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence must be within [0, 1]")
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans(
                user_id, filename, media_type, verdict, confidence, model_used,
                device, processing_ms, file_sha256, file_size, metadata_json,
                evidence_json, per_frame_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                filename,
                media_type,
                verdict,
                float(confidence),
                model_used,
                device,
                float(processing_ms),
                file_sha256,
                file_size,
                _json(metadata),
                _json(evidence),
                _json(per_frame),
                _now(),
            ),
        )
        return int(cursor.lastrowid or 0)


def get_scan(
    scan_id: int, user_id: int | None = None, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    query = "SELECT * FROM scans WHERE id = ?"
    params: list[Any] = [scan_id]
    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)
    with connect(db_path) as conn:
        row = conn.execute(query, params).fetchone()
    return _row_to_dict(row)


def list_scans(
    user_id: int | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    query = "SELECT * FROM scans"
    params: list[Any] = []
    if user_id is not None:
        query += " WHERE user_id = ?"
        params.append(user_id)
    query += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    with connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def count_scans(user_id: int | None = None, db_path: Path | str | None = None) -> int:
    query = "SELECT COUNT(*) AS n FROM scans"
    params: list[Any] = []
    if user_id is not None:
        query += " WHERE user_id = ?"
        params.append(user_id)
    with connect(db_path) as conn:
        row = conn.execute(query, params).fetchone()
    return int(row["n"]) if row else 0


def dashboard_stats(
    user_id: int | None = None, db_path: Path | str | None = None
) -> dict[str, Any]:
    """Aggregate counts for the dashboard (no per-user data leaks)."""
    where = " WHERE user_id = ?" if user_id is not None else ""
    params: list[Any] = [user_id] if user_id is not None else []
    with connect(db_path) as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM scans{where}", params).fetchone()
        by_verdict = conn.execute(
            f"SELECT verdict, COUNT(*) AS n FROM scans{where} GROUP BY verdict", params
        ).fetchall()
        avg = conn.execute(
            f"SELECT AVG(confidence) AS c FROM scans{where}", params
        ).fetchone()
        today = conn.execute(
            f"SELECT COUNT(*) AS n FROM scans{where}"
            + (" AND" if where else " WHERE")
            + " created_at >= ?",
            [*params, datetime.now(UTC).date().isoformat()],
        ).fetchone()
    return {
        "total": int(total["n"]) if total else 0,
        "by_verdict": {row["verdict"]: int(row["n"]) for row in by_verdict},
        "avg_confidence": float(avg["c"]) if avg and avg["c"] is not None else 0.0,
        "today": int(today["n"]) if today else 0,
    }


def scans_last_days(
    days: int = 7,
    user_id: int | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return daily scan counts for the last ``days`` days."""
    start = (datetime.now(UTC) - timedelta(days=max(1, days) - 1)).date().isoformat()
    where = " WHERE created_at >= ?"
    params: list[Any] = [start]
    if user_id is not None:
        where += " AND user_id = ?"
        params.append(user_id)
    with connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n "
            f"FROM scans{where} GROUP BY day ORDER BY day",
            params,
        ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Evaluation results
# ---------------------------------------------------------------------------
def save_eval_result(
    run_id: str,
    model: str,
    split: str,
    metrics: Any,
    source_path: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO eval_results(run_id, model, split, metrics_json, source_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, model, split) DO UPDATE SET
                metrics_json = excluded.metrics_json,
                source_path = excluded.source_path,
                created_at = excluded.created_at
            """,
            (run_id, model, split, _json(metrics), source_path, _now()),
        )
        return int(cursor.lastrowid or 0)


def list_eval_results(
    split: str | None = None, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    query = "SELECT * FROM eval_results"
    params: list[Any] = []
    if split:
        query += " WHERE split = ?"
        params.append(split)
    query += " ORDER BY created_at DESC, id DESC"
    with connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
def audit(
    action: str,
    user_id: int | None = None,
    detail: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_log(user_id, action, detail, created_at) VALUES (?, ?, ?, ?)",
            (user_id, action, detail, _now()),
        )


def list_audit(limit: int = 100, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY created_at DESC, id DESC LIMIT ?",
            (max(1, min(int(limit), 1000)),),
        ).fetchall()
    return [dict(row) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepShield database utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Create the schema")
    stats = sub.add_parser("stats", help="Print database counts")
    stats.add_argument("--user-id", type=int, default=None)
    args = parser.parse_args()

    if args.command == "init":
        path = init_db()
        print(f"Initialized {path}")
        return 0
    if args.command == "stats":
        init_db()
        print(json.dumps(dashboard_stats(args.user_id), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
