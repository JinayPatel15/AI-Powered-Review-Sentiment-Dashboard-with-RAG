from __future__ import annotations

import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.analysis import AnalysisJobManager, BatchAnalyzer, JobAlreadyRunningError
from app.analytics import get_analytics, get_trends, list_reviews
from app.config import get_settings
from app.db import count_reviews, init_db
from app.importer import import_reviews_csv
from app.qa import answer_question, default_gemini_generate
from app.rag import (
    IndexNotBuiltError,
    IndexStaleError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    build_index,
    get_index_status,
    retrieve,
)
from app.sentiment import SentimentAnalyzer

settings = get_settings()
# Backwards-compatible default manager (used when no X-Session-Id header is sent).
job_manager = AnalysisJobManager()
_session_jobs: dict[str, AnalysisJobManager] = {}
_session_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()
_index_lock = threading.Lock()
_analyzer_instance: SentimentAnalyzer | None = None
_embedder_instance: SentenceTransformerEmbedder | None = None

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=3, ge=1, le=10)


def _resolve_session(x_session_id: str | None) -> tuple[str | None, Path, Path]:
    if not x_session_id:
        return None, settings.database_path, settings.chroma_persist_dir
    sid = x_session_id.strip()
    if not SESSION_ID_PATTERN.match(sid):
        raise HTTPException(status_code=400, detail="Invalid X-Session-Id header.")
    session_root = settings.database_path.parent / "sessions" / sid
    return sid, session_root / "reviews.db", session_root / "chroma"


def _get_job_manager(sid: str | None) -> AnalysisJobManager:
    if sid is None:
        return job_manager
    with _registry_lock:
        mgr = _session_jobs.get(sid)
        if mgr is None:
            mgr = AnalysisJobManager()
            _session_jobs[sid] = mgr
        return mgr


def _get_index_lock(sid: str | None) -> threading.Lock:
    if sid is None:
        return _index_lock
    with _registry_lock:
        lock = _session_locks.get(sid)
        if lock is None:
            lock = threading.Lock()
            _session_locks[sid] = lock
        return lock


def _empty_analytics() -> dict[str, Any]:
    return {
        "total_reviews": 0,
        "analyzed_reviews": 0,
        "unanalyzed_reviews": 0,
        "average_rating": None,
        "sentiment_counts": {"positive": 0, "neutral": 0, "negative": 0},
        "sentiment_percentages": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
        "rating_distribution": [{"rating": star, "count": 0} for star in range(1, 6)],
        "trends": [],
        "product_breakdown": [],
        "products": [],
    }


def get_sentiment_analyzer() -> BatchAnalyzer:
    global _analyzer_instance
    if _analyzer_instance is None or _analyzer_instance.model_id != settings.sentiment_model_id:
        _analyzer_instance = SentimentAnalyzer(settings.sentiment_model_id)
    return _analyzer_instance


def get_embedder() -> TextEmbedder:
    global _embedder_instance
    if _embedder_instance is None or _embedder_instance.model_id != settings.embedding_model_id:
        _embedder_instance = SentenceTransformerEmbedder(settings.embedding_model_id)
    return _embedder_instance


def get_gemini_generator():
    return default_gemini_generate


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(settings.database_path)
    yield


app = FastAPI(title="Local Review Analytics API", version="0.3.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check(x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    _sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    try:
        total = count_reviews(db_path) if db_path.is_file() else 0
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
    return {
        "status": "ok",
        "database": "ok",
        "review_count": total,
        "model_id": settings.sentiment_model_id,
        "embedding_model_id": settings.embedding_model_id,
    }


@app.post("/api/reviews/import")
async def import_reviews_endpoint(
    file: UploadFile = File(...),
    replace: bool = Form(False),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    mgr = _get_job_manager(sid)
    if replace and mgr.is_running():
        raise HTTPException(
            status_code=409,
            detail="Cannot replace dataset while a sentiment analysis job is running.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        report = import_reviews_csv(content, db_path=db_path, replace=replace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return report


@app.post("/api/analysis/start", status_code=202)
def start_analysis(x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    if sid is not None and (not db_path.is_file() or count_reviews(db_path) == 0):
        raise HTTPException(status_code=400, detail="Import a CSV dataset before running analysis.")
    mgr = _get_job_manager(sid)
    try:
        return mgr.start(
            db_path=db_path,
            analyzer_factory=get_sentiment_analyzer,
            model_id=settings.sentiment_model_id,
            batch_size=settings.sentiment_batch_size,
        )
    except JobAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/analysis/status")
def get_analysis_status(x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    sid, _db_path, _chroma_dir = _resolve_session(x_session_id)
    return _get_job_manager(sid).get_status()


@app.get("/api/analytics")
def analytics_endpoint(
    product_id: str | None = Query(default=None),
    rating: int | None = Query(default=None, ge=1, le=5),
    sentiment: str | None = Query(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    _sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    if not db_path.is_file():
        return _empty_analytics()
    try:
        return get_analytics(
            db_path=db_path,
            product_id=product_id,
            rating=rating,
            sentiment=sentiment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/trends")
def trends_endpoint(
    product_id: str | None = Query(default=None),
    x_session_id: str | None = Header(default=None),
) -> list[dict[str, Any]]:
    _sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    if not db_path.is_file():
        return []
    return get_trends(db_path=db_path, product_id=product_id)


@app.get("/api/reviews")
def list_reviews_endpoint(
    product_id: str | None = Query(default=None),
    rating: int | None = Query(default=None, ge=1, le=5),
    sentiment: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    _sid, db_path, _chroma_dir = _resolve_session(x_session_id)
    if not db_path.is_file():
        return {"items": [], "total": 0, "page": page, "page_size": page_size, "total_pages": 1}
    try:
        return list_reviews(
            db_path=db_path,
            product_id=product_id,
            rating=rating,
            sentiment=sentiment,
            page=page,
            page_size=page_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/index/status")
def index_status_endpoint(x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    _sid, db_path, chroma_dir = _resolve_session(x_session_id)
    if not db_path.is_file():
        return {
            "exists": False,
            "is_stale": True,
            "reason": "not_built",
            "model_id": None,
            "expected_model_id": settings.embedding_model_id,
            "review_count": 0,
            "current_review_count": 0,
            "chunk_count": 0,
            "built_at": None,
        }
    return get_index_status(
        db_path=db_path,
        persist_dir=chroma_dir,
        expected_model_id=settings.embedding_model_id,
    )


@app.post("/api/index/build")
def build_index_endpoint(x_session_id: str | None = Header(default=None)) -> dict[str, Any]:
    sid, db_path, chroma_dir = _resolve_session(x_session_id)
    if sid is not None and (not db_path.is_file() or count_reviews(db_path) == 0):
        raise HTTPException(status_code=400, detail="Import a CSV dataset before building the index.")
    if _get_job_manager(sid).is_running():
        raise HTTPException(
            status_code=409,
            detail="Wait for the sentiment analysis job to finish before building the index.",
        )
    lock = _get_index_lock(sid)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Index build is already in progress.")
    try:
        return build_index(
            db_path=db_path,
            persist_dir=chroma_dir,
            embedder=get_embedder(),
            batch_size=settings.embedding_batch_size,
        )
    finally:
        lock.release()


@app.post("/api/ask")
def ask_endpoint(
    request: AskRequest,
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    _sid, db_path, chroma_dir = _resolve_session(x_session_id)
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if not db_path.is_file() or count_reviews(db_path) == 0:
        raise HTTPException(status_code=400, detail="Import a CSV dataset and build the index first.")

    try:
        evidence = retrieve(
            question=question,
            db_path=db_path,
            persist_dir=chroma_dir,
            embedder=get_embedder(),
            k=request.k,
        )
    except (IndexNotBuiltError, IndexStaleError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return answer_question(
        question=question,
        evidence=evidence,
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        generator=get_gemini_generator(),
    )
