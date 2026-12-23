from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ROOT_DIR, get_settings
from app.db import init_db
from app.rag import (
    IndexNotBuiltError,
    IndexStaleError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    compute_dataset_snapshot,
    get_index_status,
    retrieve,
)

REQUIRED_QUESTION_COUNT = 25
EVAL_K = 3
DEFAULT_QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.jsonl"
DEFAULT_RESULTS_PATH = ROOT_DIR / "eval" / "results.csv"
DEFAULT_SUMMARY_PATH = ROOT_DIR / "eval" / "summary.json"


def _normalize_question(text: str) -> str:
    return " ".join(text.split()).lower()


def compute_hit_at_3(hits: int, denominator: int = REQUIRED_QUESTION_COUNT) -> float:
    """Compute Hit@3 percentage: (hits / 25) * 100."""
    if denominator <= 0:
        raise ValueError("Denominator must be positive.")
    return round((hits / denominator) * 100.0, 2)


def load_and_validate_questions(
    questions_path: Path,
    valid_review_ids: set[str],
) -> list[dict[str, Any]]:
    if not questions_path.is_file():
        raise ValueError(f"Questions file not found: {questions_path}")

    raw_lines = [
        line.strip()
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(raw_lines) != REQUIRED_QUESTION_COUNT:
        raise ValueError(
            f"Expected exactly {REQUIRED_QUESTION_COUNT} questions, found {len(raw_lines)}."
        )

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    for line_no, line in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc})") from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: each entry must be a JSON object.")

        qid = str(obj.get("question_id", "")).strip()
        if not qid:
            raise ValueError(f"Line {line_no}: 'question_id' must be a non-empty string.")
        if qid in seen_ids:
            raise ValueError(f"Line {line_no}: duplicate question_id '{qid}'.")

        question = str(obj.get("question", "")).strip()
        if not question:
            raise ValueError(f"Line {line_no} ({qid}): 'question' must be filled in before running evaluation.")
        norm_q = _normalize_question(question)
        if norm_q in seen_questions:
            raise ValueError(f"Line {line_no} ({qid}): duplicate question text.")

        raw_rel = obj.get("relevant_review_ids")
        if not isinstance(raw_rel, list) or not raw_rel:
            raise ValueError(
                f"Line {line_no} ({qid}): 'relevant_review_ids' must be a non-empty list of valid review IDs."
            )

        rel_ids: list[str] = []
        seen_rel: set[str] = set()
        for item in raw_rel:
            rid = str(item).strip()
            if not rid:
                raise ValueError(f"Line {line_no} ({qid}): blank ID in 'relevant_review_ids'.")
            if rid not in valid_review_ids:
                raise ValueError(
                    f"Line {line_no} ({qid}): relevant_review_id '{rid}' does not exist in the frozen dataset."
                )
            if rid not in seen_rel:
                seen_rel.add(rid)
                rel_ids.append(rid)

        seen_ids.add(qid)
        seen_questions.add(norm_q)
        validated.append(
            {
                "question_id": qid,
                "question": question,
                "relevant_review_ids": rel_ids,
            }
        )

    return validated


def run_evaluation(
    questions_path: Path,
    db_path: Path,
    persist_dir: Path,
    embedder: TextEmbedder,
    results_csv_path: Path = DEFAULT_RESULTS_PATH,
    summary_json_path: Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Evaluate production retrieve(question, k=3) without calling Gemini."""
    if not db_path.is_file():
        raise ValueError(f"Database file not found: {db_path}. Import a dataset first.")
    init_db(db_path)
    review_count, dataset_fp, records = compute_dataset_snapshot(db_path)
    valid_review_ids = {str(r["review_id"]) for r in records}

    questions = load_and_validate_questions(questions_path, valid_review_ids)

    status = get_index_status(db_path, persist_dir, expected_model_id=embedder.model_id)
    if not status["exists"]:
        raise IndexNotBuiltError("Search index has not been built yet. Build the index first.")
    if status["is_stale"]:
        raise IndexStaleError(
            f"Search index is stale ({status['reason']}). Rebuild the index before running evaluation."
        )

    rows: list[dict[str, Any]] = []
    hits = 0
    latencies: list[float] = []

    for item in questions:
        rel_ids = item["relevant_review_ids"]
        rel_set = set(rel_ids)

        t0 = time.perf_counter()
        retrieved = retrieve(
            question=item["question"],
            db_path=db_path,
            persist_dir=persist_dir,
            embedder=embedder,
            k=EVAL_K,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        latencies.append(latency_ms)

        retrieved_ids = [str(hit["review_id"]) for hit in retrieved]
        distances = [f"{float(hit['distance']):.6f}" for hit in retrieved]
        is_hit = any(rid in rel_set for rid in retrieved_ids)
        if is_hit:
            hits += 1

        rows.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "relevant_review_ids": ";".join(rel_ids),
                "retrieved_review_ids": ";".join(retrieved_ids),
                "distances": ";".join(distances),
                "hit": int(is_hit),
                "latency_ms": latency_ms,
            }
        )

    misses = REQUIRED_QUESTION_COUNT - hits
    hit_at_3 = compute_hit_at_3(hits, REQUIRED_QUESTION_COUNT)
    mean_latency_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    index_fp = hashlib.sha256(f"{embedder.model_id}\x1f{dataset_fp}".encode("utf-8")).hexdigest()

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with results_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "question_id",
                "question",
                "relevant_review_ids",
                "retrieved_review_ids",
                "distances",
                "hit",
                "latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "k": EVAL_K,
        "total_questions": REQUIRED_QUESTION_COUNT,
        "hits": hits,
        "misses": misses,
        "hit_at_3": hit_at_3,
        "mean_latency_ms": mean_latency_ms,
        "model_id": embedder.model_id,
        "dataset_fingerprint": dataset_fp,
        "index_fingerprint": index_fp,
        "dataset_review_count": review_count,
        "indexed_chunk_count": int(status["chunk_count"]),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate production retrieve(question, k=3) Hit@3 without calling Gemini."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--chroma-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    db_path = args.db_path.resolve() if args.db_path else settings.database_path
    chroma_dir = args.chroma_dir.resolve() if args.chroma_dir else settings.chroma_persist_dir
    embedder = SentenceTransformerEmbedder(settings.embedding_model_id)

    try:
        summary = run_evaluation(
            questions_path=args.questions.resolve(),
            db_path=db_path,
            persist_dir=chroma_dir,
            embedder=embedder,
            results_csv_path=args.results.resolve(),
            summary_json_path=args.summary.resolve(),
        )
    except (ValueError, IndexNotBuiltError, IndexStaleError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
