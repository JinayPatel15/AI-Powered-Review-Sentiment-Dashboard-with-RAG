from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Union

import pandas as pd

from app.db import connect, init_db

# Map normalized lowercase header names -> canonical column names.
COLUMN_ALIASES: dict[str, str] = {
    "review_id": "review_id",
    "review id": "review_id",
    "id": "review_id",
    "review_text": "review_text",
    "review text": "review_text",
    "review": "review_text",
    "text": "review_text",
    "comment": "review_text",
    "feedback": "review_text",
    "body": "review_text",
    "product_id": "product_id",
    "product id": "product_id",
    "clothing id": "product_id",
    "product": "product_id",
    "item_id": "product_id",
    "item id": "product_id",
    "sku": "product_id",
    "asin": "product_id",
    "rating": "rating",
    "stars": "rating",
    "score": "rating",
    "star_rating": "rating",
    "star rating": "rating",
    "review_date": "review_date",
    "review date": "review_date",
    "date": "review_date",
    "created_at": "review_date",
    "timestamp": "review_date",
}

REQUIRED_COLUMNS = ("review_text", "product_id", "rating")


@dataclass(frozen=True)
class PreparedReview:
    review_id: str
    product_id: str
    review_text: str
    review_text_norm: str
    rating: int
    review_date: str | None


def normalize_text(text: str) -> str:
    return " ".join(text.split()).lower()


def generate_stable_id(product_id: str, review_text_norm: str) -> str:
    digest = hashlib.sha256(f"{product_id}\x1f{review_text_norm}".encode("utf-8")).hexdigest()
    return f"rev_{digest[:16]}"


def normalize_date(raw: str) -> str | None:
    """Parse optional review_date into canonical YYYY-MM-DD, or None if blank/invalid."""
    value = raw.strip()
    if not value:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def parse_rating(raw: str) -> int | None:
    value = raw.strip()
    if not value:
        return None
    try:
        num = float(value)
    except ValueError:
        return None
    if not math.isfinite(num) or not num.is_integer():
        return None
    rating = int(num)
    if rating < 1 or rating > 5:
        return None
    return rating


def _map_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    seen_targets: set[str] = set()

    for col in df.columns:
        normalized = " ".join(str(col).strip().lower().split())
        target = COLUMN_ALIASES.get(normalized)
        if target is None:
            continue
        if target in seen_targets:
            raise ValueError(f"Duplicate mapped column for '{target}' (header: '{col}')")
        rename_map[col] = target
        seen_targets.add(target)

    missing = [col for col in REQUIRED_COLUMNS if col not in seen_targets]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    return df.rename(columns=rename_map)


def _read_csv_dataframe(source: Union[Path, str, bytes, BinaryIO]) -> pd.DataFrame:
    if isinstance(source, bytes):
        buffer: Any = io.BytesIO(source)
    else:
        buffer = source

    try:
        return pd.read_csv(buffer, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc


def import_reviews_csv(
    source: Union[Path, str, bytes, BinaryIO],
    db_path: Path,
    replace: bool = False,
) -> dict[str, Any]:
    """Parse, validate, deduplicate, and persist reviews from a CSV in one transaction."""
    df = _map_columns(_read_csv_dataframe(source))

    init_db(db_path)

    breakdown = {
        "blank_text": 0,
        "missing_product_id": 0,
        "invalid_rating": 0,
        "duplicate_pair": 0,
        "duplicate_id": 0,
    }

    has_review_id = "review_id" in df.columns
    has_review_date = "review_date" in df.columns

    accepted_rows: list[PreparedReview] = []
    seen_pairs: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()

    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")

        if not replace:
            for existing in conn.execute("SELECT review_id, product_id, review_text_norm FROM reviews"):
                seen_ids.add(existing["review_id"])
                seen_pairs.add((existing["product_id"], existing["review_text_norm"]))

        for record in df.to_dict(orient="records"):
            review_text = str(record.get("review_text", "")).strip()
            if not review_text:
                breakdown["blank_text"] += 1
                continue

            product_id = str(record.get("product_id", "")).strip()
            if not product_id:
                breakdown["missing_product_id"] += 1
                continue

            rating = parse_rating(str(record.get("rating", "")))
            if rating is None:
                breakdown["invalid_rating"] += 1
                continue

            review_text_norm = normalize_text(review_text)
            pair_key = (product_id, review_text_norm)
            if pair_key in seen_pairs:
                breakdown["duplicate_pair"] += 1
                continue

            raw_id = str(record.get("review_id", "")).strip() if has_review_id else ""
            review_id = raw_id or generate_stable_id(product_id, review_text_norm)
            if review_id in seen_ids:
                breakdown["duplicate_id"] += 1
                continue

            raw_date = str(record.get("review_date", "")).strip() if has_review_date else ""
            review_date = normalize_date(raw_date)

            seen_pairs.add(pair_key)
            seen_ids.add(review_id)
            accepted_rows.append(
                PreparedReview(
                    review_id=review_id,
                    product_id=product_id,
                    review_text=review_text,
                    review_text_norm=review_text_norm,
                    rating=rating,
                    review_date=review_date,
                )
            )

        if replace:
            if not accepted_rows and len(df) > 0:
                raise ValueError("Refusing to replace dataset because no valid rows were accepted.")
            conn.execute("DELETE FROM reviews")

        if accepted_rows:
            conn.executemany(
                """
                INSERT INTO reviews (
                    review_id,
                    product_id,
                    review_text,
                    review_text_norm,
                    rating,
                    review_date
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row.review_id,
                        row.product_id,
                        row.review_text,
                        row.review_text_norm,
                        row.rating,
                        row.review_date,
                    )
                    for row in accepted_rows
                ],
            )

        total_in_db = int(conn.execute("SELECT COUNT(*) AS total FROM reviews").fetchone()["total"])
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    total_rows = len(df)
    accepted = len(accepted_rows)
    rejected = sum(breakdown.values())

    return {
        "total_rows": total_rows,
        "accepted": accepted,
        "rejected": rejected,
        "replaced": replace,
        "inserted_in_db": accepted,
        "total_in_db": total_in_db,
        "rejected_breakdown": breakdown,
    }
