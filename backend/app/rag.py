from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from app.db import connect
from app.sentiment import select_device

COLLECTION_NAME = "review_chunks"
META_FILENAME = "index_meta.json"
CHROMA_UPSERT_BATCH = 256


class IndexNotBuiltError(RuntimeError):
    """Raised when retrieval is attempted before any index has been built."""


class IndexStaleError(RuntimeError):
    """Raised when the persisted index does not match current DB/model state."""


class TextEmbedder(Protocol):
    model_id: str
    max_seq_length: int

    @property
    def tokenizer(self) -> Any: ...

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]: ...


@dataclass(frozen=True)
class ReviewChunk:
    chunk_id: str
    review_id: str
    product_id: str
    rating: int
    sentiment_label: str | None
    chunk_index: int
    text: str


class SentenceTransformerEmbedder:
    """Lazy-loading cached normalized embedder with MPS/CPU auto-selection."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id
        self._requested_device = device
        self._device: str = "cpu"
        self._lock = threading.Lock()
        self._model: Any = None
        self._max_seq_length: int = 256

    @property
    def device_name(self) -> str:
        return self._device

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from sentence_transformers import SentenceTransformer

            device = self._requested_device or select_device(torch)
            try:
                model = SentenceTransformer(
                    self.model_id,
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                model = SentenceTransformer(self.model_id, device=device)

            seq_len = getattr(model, "max_seq_length", None)
            if isinstance(seq_len, int) and seq_len > 8:
                self._max_seq_length = seq_len
            self._device = device
            self._model = model

    @property
    def max_seq_length(self) -> int:
        self._ensure_loaded()
        return self._max_seq_length

    @property
    def tokenizer(self) -> Any:
        self._ensure_loaded()
        return getattr(self._model, "tokenizer", None)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        vectors = self._model.encode(
            list(texts),
            batch_size=max(1, batch_size),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _meta_path(persist_dir: Path) -> Path:
    return persist_dir / META_FILENAME


def _read_meta(persist_dir: Path) -> dict[str, Any] | None:
    path = _meta_path(persist_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_meta(persist_dir: Path, payload: dict[str, Any]) -> None:
    persist_dir.mkdir(parents=True, exist_ok=True)
    target = _meta_path(persist_dir)
    tmp = persist_dir / f"{META_FILENAME}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def compute_dataset_snapshot(db_path: Path) -> tuple[int, str, list[dict[str, Any]]]:
    """Read reviews deterministically and compute a SHA-256 dataset fingerprint."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT review_id, product_id, review_text, review_text_norm, rating, review_date, sentiment_label
            FROM reviews
            ORDER BY review_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    digest = hashlib.sha256()
    records: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        records.append(record)
        digest.update(
            (
                f"{record['review_id']}\x1f{record['product_id']}\x1f"
                f"{record['review_text_norm']}\x1f{record['rating']}\x1f"
                f"{record['review_date'] or ''}\n"
            ).encode("utf-8")
        )
    return len(records), digest.hexdigest(), records


def chunk_review_text(
    text: str,
    tokenizer: Any = None,
    max_seq_length: int = 256,
    overlap: int = 24,
) -> list[str]:
    """Split text into chunks strictly within the embedding model token limit."""
    cleaned = text.strip()
    if not cleaned:
        return []

    # Reserve room for special tokens (e.g. [CLS], [SEP]).
    chunk_limit = max(16, max_seq_length - 4)
    step = max(1, chunk_limit - min(overlap, chunk_limit // 2))

    # Fast path: short texts cannot exceed chunk_limit tokens (avg >= 2 chars/token).
    if len(cleaned) <= chunk_limit * 2:
        return [cleaned]

    if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
        token_ids = tokenizer.encode(cleaned, add_special_tokens=False)
        if len(token_ids) <= chunk_limit:
            return [cleaned]
        chunks: list[str] = []
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + chunk_limit]
            if not window:
                break
            piece = str(tokenizer.decode(window, skip_special_tokens=True)).strip()
            if piece:
                chunks.append(piece)
            if start + chunk_limit >= len(token_ids):
                break
        return chunks or [cleaned]

    # Fallback whitespace-word chunker (primarily for tests without a HF tokenizer).
    words = cleaned.split()
    if len(words) <= chunk_limit:
        return [cleaned]
    chunks = []
    for start in range(0, len(words), step):
        window_words = words[start : start + chunk_limit]
        if window_words:
            chunks.append(" ".join(window_words))
        if start + chunk_limit >= len(words):
            break
    return chunks


def make_chunk_id(review_id: str, chunk_index: int) -> str:
    return f"{review_id}::c{chunk_index}"


def get_index_status(
    db_path: Path,
    persist_dir: Path,
    expected_model_id: str,
) -> dict[str, Any]:
    current_count, current_fp, _ = compute_dataset_snapshot(db_path)
    meta = _read_meta(persist_dir)

    if meta is None:
        return {
            "exists": False,
            "is_stale": True,
            "reason": "not_built",
            "model_id": None,
            "expected_model_id": expected_model_id,
            "review_count": 0,
            "current_review_count": current_count,
            "chunk_count": 0,
            "built_at": None,
        }

    stored_model = meta.get("model_id")
    stored_fp = meta.get("dataset_fingerprint")
    if stored_model != expected_model_id:
        is_stale = True
        reason: str | None = "model_changed"
    elif stored_fp != current_fp:
        is_stale = True
        reason = "dataset_changed"
    else:
        is_stale = False
        reason = None

    return {
        "exists": True,
        "is_stale": is_stale,
        "reason": reason,
        "model_id": stored_model,
        "expected_model_id": expected_model_id,
        "review_count": int(meta.get("review_count", 0)),
        "current_review_count": current_count,
        "chunk_count": int(meta.get("chunk_count", 0)),
        "built_at": meta.get("built_at"),
    }


def _open_chroma_client(persist_dir: Path) -> Any:
    import chromadb

    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def build_index(
    db_path: Path,
    persist_dir: Path,
    embedder: TextEmbedder,
    batch_size: int = 64,
    upsert_batch_size: int = CHROMA_UPSERT_BATCH,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Rebuild the persistent cosine ChromaDB index cleanly with batched upserts."""
    t_start = time.perf_counter()
    review_count, dataset_fp, records = compute_dataset_snapshot(db_path)
    client = _open_chroma_client(persist_dir)

    # Always recreate cleanly so stale chunks from deleted/replaced reviews or prior models vanish.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model_id": embedder.model_id,
            "dataset_fingerprint": dataset_fp,
        },
    )

    chunks: list[ReviewChunk] = []
    if records:
        tokenizer = embedder.tokenizer
        max_len = embedder.max_seq_length
        for record in records:
            pieces = chunk_review_text(
                str(record["review_text"]),
                tokenizer=tokenizer,
                max_seq_length=max_len,
            )
            for idx, piece in enumerate(pieces):
                chunks.append(
                    ReviewChunk(
                        chunk_id=make_chunk_id(str(record["review_id"]), idx),
                        review_id=str(record["review_id"]),
                        product_id=str(record["product_id"]),
                        rating=int(record["rating"]),
                        sentiment_label=str(record["sentiment_label"])
                        if record.get("sentiment_label") is not None
                        else None,
                        chunk_index=idx,
                        text=piece,
                    )
                )

    embed_step = max(1, batch_size)
    chroma_step = max(embed_step, upsert_batch_size)
    total_chunks = len(chunks)
    for start in range(0, total_chunks, chroma_step):
        batch = chunks[start : start + chroma_step]
        embeddings = embedder.embed_texts([c.text for c in batch], batch_size=embed_step)
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=embeddings,
            metadatas=[
                {
                    "review_id": c.review_id,
                    "product_id": c.product_id,
                    "rating": c.rating,
                    "sentiment_label": c.sentiment_label or "",
                    "chunk_index": c.chunk_index,
                }
                for c in batch
            ],
        )
        if progress_callback is not None:
            progress_callback(min(start + len(batch), total_chunks), total_chunks)

    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    built_at = _utc_now_iso()
    device_name = getattr(embedder, "device_name", None)
    reviews_per_second = round(review_count / elapsed_s, 2) if review_count > 0 else 0.0
    _write_meta(
        persist_dir,
        {
            "model_id": embedder.model_id,
            "dataset_fingerprint": dataset_fp,
            "review_count": review_count,
            "chunk_count": total_chunks,
            "built_at": built_at,
        },
    )

    return {
        "exists": True,
        "is_stale": False,
        "reason": None,
        "model_id": embedder.model_id,
        "expected_model_id": embedder.model_id,
        "review_count": review_count,
        "current_review_count": review_count,
        "chunk_count": total_chunks,
        "built_at": built_at,
        "device": device_name,
        "elapsed_ms": round(elapsed_s * 1000.0, 2),
        "reviews_per_second": reviews_per_second,
    }


def retrieve(
    question: str,
    db_path: Path,
    persist_dir: Path,
    embedder: TextEmbedder,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve up to k distinct parent reviews ranked by ascending cosine distance."""
    cleaned_q = question.strip()
    if not cleaned_q:
        raise ValueError("Question cannot be empty.")

    status = get_index_status(db_path, persist_dir, expected_model_id=embedder.model_id)
    if not status["exists"]:
        raise IndexNotBuiltError("Search index has not been built yet. Build the index first.")
    if status["is_stale"]:
        raise IndexStaleError(
            f"Search index is stale ({status['reason']}). Rebuild the index before asking questions."
        )

    chunk_count = int(status["chunk_count"])
    if chunk_count == 0:
        return []

    k = max(1, k)
    client = _open_chroma_client(persist_dir)
    collection = client.get_collection(name=COLLECTION_NAME)

    query_embedding = embedder.embed_texts([cleaned_q], batch_size=1)[0]
    n_results = min(chunk_count, max(k * 4, k + 6))
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids_list = (result.get("ids") or [[]])[0]
    docs_list = (result.get("documents") or [[]])[0]
    metas_list = (result.get("metadatas") or [[]])[0]
    dists_list = (result.get("distances") or [[]])[0]

    best_by_review: dict[str, dict[str, Any]] = {}
    for chunk_id, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
        if not meta or "review_id" not in meta:
            continue
        review_id = str(meta["review_id"])
        distance = round(float(dist), 6)
        existing = best_by_review.get(review_id)
        if existing is not None and distance >= existing["distance"]:
            continue
        raw_sentiment = str(meta.get("sentiment_label") or "").strip()
        best_by_review[review_id] = {
            "review_id": review_id,
            "chunk_id": str(chunk_id),
            "product_id": str(meta.get("product_id", "")),
            "rating": int(meta["rating"]) if meta.get("rating") is not None else None,
            "sentiment_label": raw_sentiment or None,
            "excerpt": str(doc or ""),
            "distance": distance,
        }

    ranked = sorted(best_by_review.values(), key=lambda item: (item["distance"], item["review_id"]))
    return ranked[:k]
