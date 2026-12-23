from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from app.db import connect

SENTIMENT_LABELS = ("positive", "neutral", "negative")
VALID_SENTIMENT_FILTERS = (*SENTIMENT_LABELS, "unanalyzed")
MAX_PRODUCTS_BREAKDOWN = 15


def _build_where_clause(
    product_id: str | None = None,
    rating: int | None = None,
    sentiment: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if product_id is not None and product_id.strip():
        clauses.append("product_id = ?")
        params.append(product_id.strip())

    if rating is not None:
        clauses.append("rating = ?")
        params.append(int(rating))

    if sentiment is not None and sentiment.strip():
        norm_sentiment = sentiment.strip().lower()
        if norm_sentiment not in VALID_SENTIMENT_FILTERS:
            raise ValueError(
                f"Invalid sentiment filter '{sentiment}'. Expected one of: {', '.join(VALID_SENTIMENT_FILTERS)}"
            )
        if norm_sentiment == "unanalyzed":
            clauses.append("sentiment_label IS NULL")
        else:
            clauses.append("LOWER(sentiment_label) = ?")
            params.append(norm_sentiment)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _apply_dataframe_filters(
    df: pd.DataFrame,
    product_id: str | None = None,
    rating: int | None = None,
    sentiment: str | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df

    filtered = df
    if product_id is not None and product_id.strip():
        filtered = filtered[filtered["product_id"] == product_id.strip()]

    if rating is not None:
        filtered = filtered[filtered["rating"] == int(rating)]

    if sentiment is not None and sentiment.strip():
        norm_sentiment = sentiment.strip().lower()
        if norm_sentiment not in VALID_SENTIMENT_FILTERS:
            raise ValueError(
                f"Invalid sentiment filter '{sentiment}'. Expected one of: {', '.join(VALID_SENTIMENT_FILTERS)}"
            )
        if norm_sentiment == "unanalyzed":
            filtered = filtered[filtered["sentiment_label"].isna()]
        else:
            filtered = filtered[filtered["sentiment_label"].fillna("").str.lower() == norm_sentiment]

    return filtered


def _compute_trends(filtered: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate analyzed sentiment counts over time (day, month, or quarter)."""
    if filtered.empty or "review_date" not in filtered.columns:
        return []

    dated = filtered[filtered["sentiment_label"].notna() & filtered["review_date"].notna()].copy()
    if dated.empty:
        return []

    dated["parsed_date"] = pd.to_datetime(dated["review_date"], errors="coerce")
    dated = dated[dated["parsed_date"].notna()]
    if dated.empty:
        return []

    span_days = int((dated["parsed_date"].max() - dated["parsed_date"].min()).days)
    if span_days <= 31:
        dated["period"] = dated["parsed_date"].dt.strftime("%Y-%m-%d")
    elif span_days <= 365:
        dated["period"] = dated["parsed_date"].dt.strftime("%Y-%m")
    else:
        dated["period"] = dated["parsed_date"].dt.to_period("Q").astype(str)

    dated["sentiment_norm"] = dated["sentiment_label"].astype(str).str.strip().str.lower()
    dated["positive"] = (dated["sentiment_norm"] == "positive").astype(int)
    dated["neutral"] = (dated["sentiment_norm"] == "neutral").astype(int)
    dated["negative"] = (dated["sentiment_norm"] == "negative").astype(int)

    grouped = (
        dated.groupby("period", as_index=False)
        .agg(
            positive=("positive", "sum"),
            neutral=("neutral", "sum"),
            negative=("negative", "sum"),
        )
        .sort_values("period", ascending=True)
    )
    return [
        {
            "period": str(row["period"]),
            "positive": int(row["positive"]),
            "neutral": int(row["neutral"]),
            "negative": int(row["negative"]),
        }
        for row in grouped.to_dict(orient="records")
    ]


def get_analytics(
    db_path: Path,
    product_id: str | None = None,
    rating: int | None = None,
    sentiment: str | None = None,
) -> dict[str, Any]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT product_id, rating, review_date, sentiment_label
            FROM reviews
            """
        ).fetchall()
    finally:
        conn.close()

    df = pd.DataFrame(
        [dict(row) for row in rows],
        columns=["product_id", "rating", "review_date", "sentiment_label"],
    )

    products = (
        sorted(df["product_id"].dropna().astype(str).unique().tolist())
        if not df.empty
        else []
    )

    filtered = _apply_dataframe_filters(df, product_id=product_id, rating=rating, sentiment=sentiment)

    total_reviews = int(len(filtered))
    if not filtered.empty:
        filtered = filtered.copy()
        filtered["rating"] = pd.to_numeric(filtered["rating"], errors="coerce")
        sentiment_series = filtered["sentiment_label"].dropna().astype(str).str.strip().str.lower()
        analyzed_reviews = int(len(sentiment_series))
        avg_val = filtered["rating"].mean()
        average_rating = round(float(avg_val), 2) if pd.notna(avg_val) else None
    else:
        sentiment_series = pd.Series(dtype="object")
        analyzed_reviews = 0
        average_rating = None

    unanalyzed_reviews = total_reviews - analyzed_reviews

    value_counts = sentiment_series.value_counts().to_dict()
    sentiment_counts = {label: int(value_counts.get(label, 0)) for label in SENTIMENT_LABELS}
    sentiment_percentages = {
        label: round((sentiment_counts[label] / analyzed_reviews) * 100.0, 1)
        if analyzed_reviews > 0
        else 0.0
        for label in SENTIMENT_LABELS
    }

    if not filtered.empty:
        rating_counts = filtered["rating"].value_counts().to_dict()
    else:
        rating_counts = {}
    rating_distribution = [
        {"rating": star, "count": int(rating_counts.get(star, 0))}
        for star in range(1, 6)
    ]

    product_breakdown: list[dict[str, Any]] = []
    if not filtered.empty:
        prod_df = filtered.copy()
        prod_df["sentiment_norm"] = prod_df["sentiment_label"].fillna("").astype(str).str.strip().str.lower()
        prod_df["is_analyzed"] = prod_df["sentiment_label"].notna().astype(int)
        prod_df["is_positive"] = (prod_df["sentiment_norm"] == "positive").astype(int)
        prod_df["is_neutral"] = (prod_df["sentiment_norm"] == "neutral").astype(int)
        prod_df["is_negative"] = (prod_df["sentiment_norm"] == "negative").astype(int)

        grouped = (
            prod_df.groupby("product_id", as_index=False)
            .agg(
                review_count=("rating", "size"),
                analyzed_count=("is_analyzed", "sum"),
                average_rating=("rating", "mean"),
                positive_count=("is_positive", "sum"),
                neutral_count=("is_neutral", "sum"),
                negative_count=("is_negative", "sum"),
            )
            .sort_values(by=["review_count", "product_id"], ascending=[False, True])
            .head(MAX_PRODUCTS_BREAKDOWN)
        )

        for record in grouped.to_dict(orient="records"):
            analyzed_cnt = int(record["analyzed_count"])
            pos_cnt = int(record["positive_count"])
            product_breakdown.append(
                {
                    "product_id": str(record["product_id"]),
                    "review_count": int(record["review_count"]),
                    "analyzed_count": analyzed_cnt,
                    "average_rating": round(float(record["average_rating"]), 2)
                    if pd.notna(record["average_rating"])
                    else None,
                    "positive_count": pos_cnt,
                    "neutral_count": int(record["neutral_count"]),
                    "negative_count": int(record["negative_count"]),
                    "positive_pct": round((pos_cnt / analyzed_cnt) * 100.0, 1)
                    if analyzed_cnt > 0
                    else 0.0,
                }
            )

    return {
        "total_reviews": total_reviews,
        "analyzed_reviews": analyzed_reviews,
        "unanalyzed_reviews": unanalyzed_reviews,
        "average_rating": average_rating,
        "sentiment_counts": sentiment_counts,
        "sentiment_percentages": sentiment_percentages,
        "rating_distribution": rating_distribution,
        "trends": _compute_trends(filtered),
        "product_breakdown": product_breakdown,
        "products": products,
    }


def get_trends(
    db_path: Path,
    product_id: str | None = None,
) -> list[dict[str, Any]]:
    analytics = get_analytics(db_path=db_path, product_id=product_id)
    return list(analytics["trends"])


def list_reviews(
    db_path: Path,
    product_id: str | None = None,
    rating: int | None = None,
    sentiment: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    offset = (page - 1) * page_size

    where_sql, params = _build_where_clause(
        product_id=product_id,
        rating=rating,
        sentiment=sentiment,
    )

    conn = connect(db_path)
    try:
        total_row = conn.execute(
            f"SELECT COUNT(*) AS total FROM reviews {where_sql}",
            params,
        ).fetchone()
        total = int(total_row["total"]) if total_row is not None else 0

        rows = conn.execute(
            f"""
            SELECT review_id,
                   product_id,
                   review_text,
                   rating,
                   review_date,
                   sentiment_label,
                   sentiment_confidence,
                   sentiment_model_id,
                   analyzed_at
            FROM reviews
            {where_sql}
            ORDER BY created_at DESC, review_id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()
    finally:
        conn.close()

    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return {
        "items": [dict(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }
