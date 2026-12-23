from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL,
    review_text TEXT NOT NULL,
    review_text_norm TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    review_date TEXT,
    sentiment_label TEXT,
    sentiment_confidence REAL,
    sentiment_model_id TEXT,
    analyzed_at TEXT,
    analyzed_text_norm TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (product_id, review_text_norm)
);
"""

MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("sentiment_label", "TEXT"),
    ("sentiment_confidence", "REAL"),
    ("sentiment_model_id", "TEXT"),
    ("analyzed_at", "TEXT"),
    ("analyzed_text_norm", "TEXT"),
)


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Use explicit transactions (BEGIN / COMMIT / ROLLBACK) for atomic replaces and batch updates.
    conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> None:
    conn = connect(db_path)
    try:
        conn.execute(SCHEMA_SQL)
        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(reviews)").fetchall()
        }
        for col_name, col_type in MIGRATION_COLUMNS:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE reviews ADD COLUMN {col_name} {col_type}")
    finally:
        conn.close()


def count_reviews(db_path: Path) -> int:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) AS total FROM reviews").fetchone()
        return int(row["total"]) if row is not None else 0
    finally:
        conn.close()
