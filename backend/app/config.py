from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DEFAULT_BATCH_SIZE = 32
DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_BATCH_SIZE = 64
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _resolve_path(raw: str) -> Path:
    path = Path(raw.strip())
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


def _parse_positive_int(raw: str, default: int) -> int:
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    database_path: Path
    cors_origins: list[str]
    sentiment_model_id: str = DEFAULT_MODEL_ID
    sentiment_batch_size: int = DEFAULT_BATCH_SIZE
    chroma_persist_dir: Path = ROOT_DIR / "data" / "chroma"
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL_ID
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL


def get_settings() -> Settings:
    db_path = _resolve_path(os.getenv("DATABASE_PATH", "./data/reviews.db"))
    chroma_dir = _resolve_path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"))

    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    cors_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

    return Settings(
        database_path=db_path,
        cors_origins=cors_origins,
        sentiment_model_id=os.getenv("SENTIMENT_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID,
        sentiment_batch_size=_parse_positive_int(os.getenv("SENTIMENT_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)), DEFAULT_BATCH_SIZE),
        chroma_persist_dir=chroma_dir,
        embedding_model_id=os.getenv("EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL_ID).strip() or DEFAULT_EMBEDDING_MODEL_ID,
        embedding_batch_size=_parse_positive_int(
            os.getenv("EMBEDDING_BATCH_SIZE", str(DEFAULT_EMBEDDING_BATCH_SIZE)),
            DEFAULT_EMBEDDING_BATCH_SIZE,
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
    )
