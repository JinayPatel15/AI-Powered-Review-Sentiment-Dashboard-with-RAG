from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from app.db import connect, init_db
from app.sentiment import SentimentPrediction


class BatchAnalyzer(Protocol):
    model_id: str

    def predict_batch(self, texts: Sequence[str]) -> list[SentimentPrediction]: ...


class JobAlreadyRunningError(RuntimeError):
    """Raised when attempting to start an analysis job while one is already running."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _select_pending_reviews(db_path: Path, model_id: str) -> tuple[int, list[tuple[str, str, str]]]:
    conn = connect(db_path)
    try:
        total_row = conn.execute("SELECT COUNT(*) AS total FROM reviews").fetchone()
        total_reviews = int(total_row["total"]) if total_row is not None else 0

        pending_rows = conn.execute(
            """
            SELECT review_id, review_text, review_text_norm
            FROM reviews
            WHERE sentiment_model_id IS NULL
               OR sentiment_model_id != ?
               OR sentiment_label IS NULL
               OR analyzed_text_norm IS NULL
               OR analyzed_text_norm != review_text_norm
            ORDER BY created_at ASC, review_id ASC
            """,
            (model_id,),
        ).fetchall()
        pending = [
            (str(row["review_id"]), str(row["review_text"]), str(row["review_text_norm"]))
            for row in pending_rows
        ]
        return total_reviews, pending
    finally:
        conn.close()


def _save_batch_predictions(
    db_path: Path,
    batch_meta: list[tuple[str, str, str]],
    predictions: Sequence[SentimentPrediction],
) -> None:
    if len(batch_meta) != len(predictions):
        raise ValueError("Prediction count does not match input batch size.")
    analyzed_at = _utc_now_iso()
    conn = connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(
            """
            UPDATE reviews
            SET sentiment_label = ?,
                sentiment_confidence = ?,
                sentiment_model_id = ?,
                analyzed_at = ?,
                analyzed_text_norm = ?
            WHERE review_id = ?
            """,
            [
                (
                    pred.label,
                    pred.confidence,
                    pred.model_id,
                    analyzed_at,
                    text_norm,
                    review_id,
                )
                for (review_id, _text, text_norm), pred in zip(batch_meta, predictions)
            ],
        )
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


class AnalysisJobManager:
    """Manages a single background sentiment analysis job with live progress."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",
            "model_id": None,
            "total_reviews": 0,
            "total": 0,
            "processed": 0,
            "skipped": 0,
            "reviews_per_second": 0.0,
            "device": None,
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] == "running"

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(
        self,
        db_path: Path,
        analyzer_factory: Callable[[], BatchAnalyzer],
        model_id: str,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                raise JobAlreadyRunningError("An analysis job is already running.")
            self._state = {
                "status": "running",
                "model_id": model_id,
                "total_reviews": 0,
                "total": 0,
                "processed": 0,
                "skipped": 0,
                "reviews_per_second": 0.0,
                "device": None,
                "error": None,
                "started_at": _utc_now_iso(),
                "finished_at": None,
            }
            snapshot = dict(self._state)

            worker = threading.Thread(
                target=self._run,
                args=(db_path, analyzer_factory, model_id, max(1, batch_size)),
                daemon=True,
                name="sentiment-analysis-job",
            )
            self._thread = worker
            worker.start()

        return snapshot

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        return self.get_status()

    def _run(
        self,
        db_path: Path,
        analyzer_factory: Callable[[], BatchAnalyzer],
        model_id: str,
        batch_size: int,
    ) -> None:
        try:
            init_db(db_path)
            total_reviews, pending = _select_pending_reviews(db_path, model_id)
            skipped = total_reviews - len(pending)

            with self._lock:
                self._state["total_reviews"] = total_reviews
                self._state["total"] = len(pending)
                self._state["skipped"] = skipped

            if not pending:
                with self._lock:
                    self._state["status"] = "completed"
                    self._state["finished_at"] = _utc_now_iso()
                return

            analyzer = analyzer_factory()
            processed = 0
            t_start = time.perf_counter()
            for start_idx in range(0, len(pending), batch_size):
                batch_meta = pending[start_idx : start_idx + batch_size]
                batch_texts = [item[1] for item in batch_meta]
                predictions = analyzer.predict_batch(batch_texts)
                _save_batch_predictions(db_path, batch_meta, predictions)
                processed += len(batch_meta)
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                with self._lock:
                    self._state["processed"] = processed
                    self._state["reviews_per_second"] = round(processed / elapsed, 2)
                    self._state["device"] = getattr(analyzer, "device_name", None)

            with self._lock:
                self._state["status"] = "completed"
                self._state["finished_at"] = _utc_now_iso()
        except Exception as exc:
            with self._lock:
                self._state["status"] = "failed"
                self._state["error"] = str(exc) or exc.__class__.__name__
                self._state["finished_at"] = _utc_now_iso()
