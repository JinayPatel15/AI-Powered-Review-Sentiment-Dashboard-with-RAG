from __future__ import annotations

import csv
import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from app import cli, main as main_module
from app.analysis import AnalysisJobManager
from app.config import Settings
from app.db import count_reviews, init_db
from app.eval import (
    DEFAULT_QUESTIONS_PATH,
    compute_hit_at_3,
    load_and_validate_questions,
    run_evaluation,
)
from app.importer import generate_stable_id, import_reviews_csv, normalize_text
from app.rag import build_index, chunk_review_text, get_index_status, retrieve
from app.sentiment import SentimentPrediction, build_label_map, resolve_max_length

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "synthetic_reviews.csv"


class FakeAnalyzer:
    def __init__(self, model_id: str = "mock/sentiment", delay: float = 0.0, fail: bool = False) -> None:
        self.model_id = model_id
        self.delay = delay
        self.fail = fail
        self.batches: list[list[str]] = []

    def predict_batch(self, texts: Sequence[str]) -> list[SentimentPrediction]:
        batch = list(texts)
        self.batches.append(batch)
        if self.delay > 0:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("Simulated inference error")

        results: list[SentimentPrediction] = []
        for text in batch:
            low = text.lower()
            if "great" in low or "love" in low or "nice" in low:
                results.append(SentimentPrediction(label="positive", confidence=0.95, model_id=self.model_id))
            elif "bad" in low or "small" in low or "terrible" in low:
                results.append(SentimentPrediction(label="negative", confidence=0.88, model_id=self.model_id))
            else:
                results.append(SentimentPrediction(label="neutral", confidence=0.72, model_id=self.model_id))
        return results


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i for i, _ in enumerate(text.split())]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{i}" for i in token_ids)


class FakeEmbedder:
    """Deterministic normalized bag-of-keywords embedder for fast offline tests."""

    def __init__(self, model_id: str = "mock/embedder", max_seq_length: int = 24) -> None:
        self.model_id = model_id
        self.max_seq_length = max_seq_length
        self.tokenizer = None

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        import math

        vocab = ("fabric", "soft", "stitching", "tore", "size", "small", "color", "shipping")
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            raw = [1.0 if word in low else 0.0 for word in vocab]
            norm = math.sqrt(sum(v * v for v in raw))
            if norm == 0.0:
                raw[0] = 1.0
                norm = 1.0
            vectors.append([v / norm for v in raw])
        return vectors


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "test_reviews.db"
    chroma_dir = tmp_path / "chroma"
    init_db(db_path)

    test_settings = Settings(
        database_path=db_path,
        cors_origins=["http://localhost:5173"],
        sentiment_model_id="mock/sentiment",
        sentiment_batch_size=2,
        chroma_persist_dir=chroma_dir,
        embedding_model_id="mock/embedder",
        embedding_batch_size=2,
        gemini_api_key="test-key",
        gemini_model="gemini-test",
    )
    monkeypatch.setattr(main_module, "settings", test_settings)
    monkeypatch.setattr(main_module, "job_manager", AnalysisJobManager())
    return db_path


def test_health_endpoint(temp_db: Path) -> None:
    with TestClient(main_module.app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "ok",
        "review_count": 0,
        "model_id": "mock/sentiment",
        "embedding_model_id": "mock/embedder",
    }


def test_cors_header_for_local_origin(temp_db: Path) -> None:
    with TestClient(main_module.app) as client:
        response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_clothing_dataset_mapping_validation_and_dedup(temp_db: Path) -> None:
    with TestClient(main_module.app) as client:
        with FIXTURE_CSV.open("rb") as handle:
            response = client.post(
                "/api/reviews/import",
                files={"file": ("synthetic_reviews.csv", handle, "text/csv")},
                data={"replace": "true"},
            )

    assert response.status_code == 200
    body = response.json()
    assert body["total_rows"] == 6
    assert body["accepted"] == 3
    assert body["rejected"] == 3
    assert body["replaced"] is True
    assert body["total_in_db"] == 3
    assert body["rejected_breakdown"] == {
        "blank_text": 1,
        "missing_product_id": 0,
        "invalid_rating": 1,
        "duplicate_pair": 1,
        "duplicate_id": 0,
    }

    expected_id = generate_stable_id("1077", normalize_text("Great fit and soft fabric!"))
    conn = sqlite3.connect(temp_db)
    try:
        ids = {row[0] for row in conn.execute("SELECT review_id FROM reviews")}
    finally:
        conn.close()
    assert expected_id in ids


def test_stable_ids_and_canonical_columns_with_replace_transaction(temp_db: Path) -> None:
    first_csv = (
        "review_id,product_id,review_text,rating,review_date\n"
        "custom-1,p1,Love this jacket,5,2026-01-10\n"
        ",p2,Runs small,2,2026-01-11\n"
        ",p2,Bad float rating,4.5,2026-01-12\n"
    ).encode("utf-8")

    first_report = import_reviews_csv(first_csv, temp_db, replace=False)
    assert first_report["accepted"] == 2
    assert first_report["rejected"] == 1
    assert first_report["rejected_breakdown"]["invalid_rating"] == 1

    dup_report = import_reviews_csv(first_csv, temp_db, replace=False)
    assert dup_report["accepted"] == 0
    assert dup_report["rejected"] == 3
    assert dup_report["total_in_db"] == 2

    all_bad_csv = b"product_id,review_text,rating\np9,   ,5\np9,Oops,0\n"
    with pytest.raises(ValueError, match="Refusing to replace"):
        import_reviews_csv(all_bad_csv, temp_db, replace=True)
    assert count_reviews(temp_db) == 2

    replacement_csv = b"product_id,review_text,rating\np3,Fresh item,4\n"
    replace_report = import_reviews_csv(replacement_csv, temp_db, replace=True)
    assert replace_report["accepted"] == 1
    assert replace_report["replaced"] is True
    assert replace_report["total_in_db"] == 1


def test_cli_import_replace(temp_db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli.main(["import", str(FIXTURE_CSV), "--replace", "--db-path", str(temp_db)])
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["accepted"] == 3
    assert output["rejected"] == 3
    assert output["replaced"] is True


def test_model_config_helpers_and_schema_migration(tmp_path: Path) -> None:
    config = SimpleNamespace(
        max_position_embeddings=514,
        model_type="roberta",
        id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
    )
    tokenizer = SimpleNamespace(model_max_length=1000000000000000019884624838656)
    assert resolve_max_length(tokenizer, config) == 512
    assert build_label_map(config) == {0: "negative", 1: "neutral", 2: "positive"}

    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        """
        CREATE TABLE reviews (
            review_id TEXT PRIMARY KEY,
            product_id TEXT NOT NULL,
            review_text TEXT NOT NULL,
            review_text_norm TEXT NOT NULL,
            rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
            review_date TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE (product_id, review_text_norm)
        )
        """
    )
    conn.close()

    init_db(legacy_db)
    conn = sqlite3.connect(legacy_db)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(reviews)")}
    conn.close()
    assert {"sentiment_label", "sentiment_confidence", "sentiment_model_id", "analyzed_at", "analyzed_text_norm"} <= cols


def test_analysis_job_skip_unchanged_conflict_and_error(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import_reviews_csv(FIXTURE_CSV, temp_db, replace=True)

    fake = FakeAnalyzer(model_id="mock/sentiment")
    monkeypatch.setattr(main_module, "get_sentiment_analyzer", lambda: fake)

    with TestClient(main_module.app) as client:
        start_res = client.post("/api/analysis/start")
        assert start_res.status_code == 202
        final = main_module.job_manager.wait(timeout=5)
        assert final["status"] == "completed"
        assert final["total"] == 3
        assert final["processed"] == 3
        assert final["skipped"] == 0
        # Batch size is 2 -> 2 batches for 3 reviews
        assert [len(b) for b in fake.batches] == [2, 1]

        # Re-running skips all unchanged analyzed reviews without invoking inference.
        fake.batches.clear()
        rerun_res = client.post("/api/analysis/start")
        assert rerun_res.status_code == 202
        rerun_final = main_module.job_manager.wait(timeout=5)
        assert rerun_final["status"] == "completed"
        assert rerun_final["total"] == 0
        assert rerun_final["skipped"] == 3
        assert fake.batches == []

        # Simulate concurrent job returning 409 Conflict.
        gate = threading.Event()

        class BlockingAnalyzer(FakeAnalyzer):
            def predict_batch(self, texts: Sequence[str]) -> list[SentimentPrediction]:
                gate.wait(timeout=3)
                return super().predict_batch(texts)

        # Force re-analysis by clearing model id on one row.
        conn = sqlite3.connect(temp_db)
        with conn:
            conn.execute(
                "UPDATE reviews SET sentiment_model_id = 'old/model' WHERE review_id = (SELECT review_id FROM reviews LIMIT 1)"
            )
        conn.close()

        monkeypatch.setattr(main_module, "get_sentiment_analyzer", lambda: BlockingAnalyzer(model_id="mock/sentiment"))
        r1 = client.post("/api/analysis/start")
        assert r1.status_code == 202
        r2 = client.post("/api/analysis/start")
        assert r2.status_code == 409
        gate.set()
        assert main_module.job_manager.wait(timeout=5)["status"] == "completed"

        # Simulate failing analyzer -> job status 'failed' with error message.
        conn = sqlite3.connect(temp_db)
        with conn:
            conn.execute("UPDATE reviews SET sentiment_label = NULL")
        conn.close()
        monkeypatch.setattr(main_module, "get_sentiment_analyzer", lambda: FakeAnalyzer(fail=True))
        fail_res = client.post("/api/analysis/start")
        assert fail_res.status_code == 202
        fail_status = main_module.job_manager.wait(timeout=5)
        assert fail_status["status"] == "failed"
        assert "Simulated inference error" in (fail_status["error"] or "")


def test_analytics_and_paginated_reviews_with_filters(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(main_module.app) as client:
        # Empty DB state
        empty_analytics = client.get("/api/analytics")
        assert empty_analytics.status_code == 200
        assert empty_analytics.json()["total_reviews"] == 0
        assert empty_analytics.json()["average_rating"] is None
        assert empty_analytics.json()["sentiment_percentages"] == {
            "positive": 0.0,
            "neutral": 0.0,
            "negative": 0.0,
        }

        # Import 4 rows, analyze only with fake analyzer, then add 1 unanalyzed row
        csv_data = (
            "product_id,review_text,rating\n"
            "p1,Great quality shirt,5\n"
            "p1,Nice fabric,4\n"
            "p2,Runs small and tight,2\n"
            "p2,Average everyday fit,3\n"
        ).encode("utf-8")
        import_reviews_csv(csv_data, temp_db, replace=True)

        monkeypatch.setattr(main_module, "get_sentiment_analyzer", lambda: FakeAnalyzer(model_id="mock/sentiment"))
        client.post("/api/analysis/start")
        assert main_module.job_manager.wait(timeout=5)["status"] == "completed"

        extra_csv = b"product_id,review_text,rating\np3,Unanalyzed review,1\n"
        import_reviews_csv(extra_csv, temp_db, replace=False)

        full = client.get("/api/analytics").json()
        assert full["total_reviews"] == 5
        assert full["analyzed_reviews"] == 4
        assert full["unanalyzed_reviews"] == 1
        assert full["average_rating"] == 3.0
        # Percentages are among analyzed reviews (4): 2 pos = 50%, 1 neu = 25%, 1 neg = 25%
        assert full["sentiment_percentages"] == {
            "positive": 50.0,
            "neutral": 25.0,
            "negative": 25.0,
        }
        assert len(full["rating_distribution"]) == 5
        assert full["products"] == ["p1", "p2", "p3"]
        assert full["product_breakdown"][0]["product_id"] == "p1"
        assert full["product_breakdown"][0]["positive_pct"] == 100.0

        # Filter by product and sentiment
        filtered = client.get("/api/analytics", params={"product_id": "p2", "sentiment": "negative"}).json()
        assert filtered["total_reviews"] == 1
        assert filtered["sentiment_counts"]["negative"] == 1

        # Invalid sentiment filter -> 400
        bad_filter = client.get("/api/analytics", params={"sentiment": "angry"})
        assert bad_filter.status_code == 400

        # Paginated reviews
        page1 = client.get("/api/reviews", params={"page": 1, "page_size": 2}).json()
        assert page1["total"] == 5
        assert page1["total_pages"] == 3
        assert len(page1["items"]) == 2

        pos_reviews = client.get("/api/reviews", params={"sentiment": "positive"}).json()
        assert pos_reviews["total"] == 2
        assert all(item["sentiment_label"] == "positive" for item in pos_reviews["items"])


def test_chunking_persistent_chromadb_retrieval_and_staleness(temp_db: Path) -> None:
    chroma_dir = main_module.settings.chroma_persist_dir

    # Chunking splits long reviews within model token limit.
    long_text = " ".join(f"word{i}" for i in range(60))
    tok_chunks = chunk_review_text(long_text, tokenizer=FakeTokenizer(), max_seq_length=24, overlap=4)
    assert len(tok_chunks) > 1
    assert all(len(c.split()) <= 20 for c in tok_chunks)

    # Index initially not built.
    st0 = get_index_status(temp_db, chroma_dir, expected_model_id="mock/embedder")
    assert st0["exists"] is False and st0["is_stale"] is True and st0["reason"] == "not_built"

    # Multi-chunk review + 2 other distinct reviews.
    long_fabric_review = " ".join(["soft fabric"] * 20)
    csv_bytes = (
        "review_id,product_id,review_text,rating\n"
        f"r1,p1,{long_fabric_review},5\n"
        "r2,p2,Poor stitching tore quickly,1\n"
        "r3,p3,Runs small in size,2\n"
        "r4,p4,Great color option,4\n"
    ).encode("utf-8")
    import_reviews_csv(csv_bytes, temp_db, replace=True)

    embedder = FakeEmbedder(model_id="mock/embedder", max_seq_length=24)
    built = build_index(temp_db, chroma_dir, embedder=embedder, batch_size=2)
    assert built["is_stale"] is False
    assert built["review_count"] == 4
    assert built["chunk_count"] > 4  # r1 split into multiple chunks

    # Retrieve returns k=3 DISTINCT parent review IDs, with r1 first for fabric query.
    hits = retrieve("soft fabric", db_path=temp_db, persist_dir=chroma_dir, embedder=embedder, k=3)
    assert len(hits) == 3
    hit_ids = [h["review_id"] for h in hits]
    assert len(hit_ids) == len(set(hit_ids))
    assert hit_ids[0] == "r1"
    assert hits[0]["distance"] <= hits[1]["distance"]

    # Model change invalidates index.
    model_stale = get_index_status(temp_db, chroma_dir, expected_model_id="other/model")
    assert model_stale["is_stale"] is True and model_stale["reason"] == "model_changed"

    # Dataset change invalidates index.
    import_reviews_csv(b"review_id,product_id,review_text,rating\nr5,p5,Fast shipping,5\n", temp_db, replace=False)
    data_stale = get_index_status(temp_db, chroma_dir, expected_model_id="mock/embedder")
    assert data_stale["is_stale"] is True and data_stale["reason"] == "dataset_changed"
    with pytest.raises(Exception, match="stale"):
        retrieve("shipping", db_path=temp_db, persist_dir=chroma_dir, embedder=embedder, k=3)


def test_ask_endpoint_mocked_generation_citations_and_fallbacks(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = FakeEmbedder(model_id="mock/embedder", max_seq_length=24)
    monkeypatch.setattr(main_module, "get_embedder", lambda: embedder)

    csv_bytes = (
        "review_id,product_id,review_text,rating\n"
        "rev_1,p1,Super soft fabric and great fit,5\n"
        "rev_2,p2,Poor stitching tore after wash,1\n"
    ).encode("utf-8")
    import_reviews_csv(csv_bytes, temp_db, replace=True)

    with TestClient(main_module.app) as client:
        # Ask before index built -> 409
        pre = client.post("/api/ask", json={"question": "How is the fabric?"})
        assert pre.status_code == 409

        # Build index
        b = client.post("/api/index/build")
        assert b.status_code == 200 and b.json()["is_stale"] is False

        # Valid grounded answer with one real citation and one hallucinated ID filtered out.
        monkeypatch.setattr(
            main_module,
            "get_gemini_generator",
            lambda: lambda prompt, key, model: json.dumps(
                {
                    "answer": "Shoppers praise the soft fabric [rev_1] [fake_id].",
                    "cited_review_ids": ["rev_1", "fake_id"],
                    "sufficient_evidence": True,
                }
            ),
        )
        ok_res = client.post("/api/ask", json={"question": "How is the fabric?", "k": 3})
        assert ok_res.status_code == 200
        ok_body = ok_res.json()
        assert ok_body["status"] == "ok"
        assert ok_body["cited_review_ids"] == ["rev_1"]
        assert ok_body["invalid_cited_ids"] == ["fake_id"]
        assert len(ok_body["evidence"]) == 2

        # Insufficient evidence status.
        monkeypatch.setattr(
            main_module,
            "get_gemini_generator",
            lambda: lambda prompt, key, model: json.dumps(
                {
                    "answer": "There is insufficient evidence about waterproof ratings.",
                    "cited_review_ids": [],
                    "sufficient_evidence": False,
                }
            ),
        )
        insuff = client.post("/api/ask", json={"question": "Is it waterproof?"})
        assert insuff.status_code == 200
        assert insuff.json()["status"] == "insufficient_evidence"

        # Generation failure returns evidence with explicit status.
        def failing_gen(prompt: str, key: str, model: str) -> str:
            raise RuntimeError("Gemini quota exceeded")

        monkeypatch.setattr(main_module, "get_gemini_generator", lambda: failing_gen)
        fail = client.post("/api/ask", json={"question": "How is the stitching?"})
        assert fail.status_code == 200
        fail_body = fail.json()
        assert fail_body["status"] == "generation_failed"
        assert fail_body["error"] == "Gemini quota exceeded"
        assert len(fail_body["evidence"]) == 2

        # Missing API key returns evidence with explicit 'no_api_key' status.
        no_key_settings = Settings(
            database_path=main_module.settings.database_path,
            cors_origins=main_module.settings.cors_origins,
            sentiment_model_id=main_module.settings.sentiment_model_id,
            sentiment_batch_size=main_module.settings.sentiment_batch_size,
            chroma_persist_dir=main_module.settings.chroma_persist_dir,
            embedding_model_id=main_module.settings.embedding_model_id,
            embedding_batch_size=main_module.settings.embedding_batch_size,
            gemini_api_key="",
            gemini_model="gemini-test",
        )
        monkeypatch.setattr(main_module, "settings", no_key_settings)
        nokey = client.post("/api/ask", json={"question": "How is the fabric?"})
        assert nokey.status_code == 200
        nokey_body = nokey.json()
        assert nokey_body["status"] == "no_api_key"
        assert len(nokey_body["evidence"]) == 2


def test_eval_template_validation_and_hit_at_3_metric(temp_db: Path, tmp_path: Path) -> None:
    # Template file has 25 rows with required keys and no invented ground truth.
    raw_lines = [line for line in DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 25
    sample = json.loads(raw_lines[0])
    assert set(sample.keys()) == {"question_id", "question", "relevant_review_ids"}
    assert sample["question"] == "" and sample["relevant_review_ids"] == []

    # Unlabeled template must fail validation.
    with pytest.raises(ValueError, match="must be filled in"):
        load_and_validate_questions(DEFAULT_QUESTIONS_PATH, {"r1"})

    # Hit@3 formula check: (hits / 25) * 100
    assert compute_hit_at_3(20, 25) == 80.0
    assert compute_hit_at_3(0, 25) == 0.0
    assert compute_hit_at_3(25, 25) == 100.0

    # Prepare frozen dataset with r1 uniquely matching "soft fabric color" so top-3 is deterministic.
    rows_csv = ["review_id,product_id,review_text,rating"]
    for i in range(1, 26):
        if i == 1:
            text = "soft fabric color"
        elif i <= 20:
            text = "soft fabric"
        else:
            text = "poor stitching tore"
        rows_csv.append(f"r{i},p{i},{text} item{i},5")
    import_reviews_csv("\n".join(rows_csv).encode("utf-8"), temp_db, replace=True)

    embedder = FakeEmbedder(model_id="mock/embedder", max_seq_length=24)
    chroma_dir = main_module.settings.chroma_persist_dir
    build_index(temp_db, chroma_dir, embedder=embedder, batch_size=8)

    # Validation rejects wrong count, duplicate IDs, duplicate questions, and unknown review IDs.
    bad_count = tmp_path / "bad_count.jsonl"
    bad_count.write_text(
        json.dumps({"question_id": "q1", "question": "q", "relevant_review_ids": ["r1"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly 25"):
        load_and_validate_questions(bad_count, {f"r{i}" for i in range(1, 26)})

    bad_id_lines = [
        json.dumps({"question_id": f"q{i}", "question": f"unique question {i}", "relevant_review_ids": ["unknown" if i == 1 else "r1"]})
        for i in range(1, 26)
    ]
    bad_id_file = tmp_path / "bad_id.jsonl"
    bad_id_file.write_text("\n".join(bad_id_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not exist"):
        load_and_validate_questions(bad_id_file, {f"r{i}" for i in range(1, 26)})

    dup_q_lines = [
        json.dumps({"question_id": f"q{i}", "question": "same question" if i <= 2 else f"q text {i}", "relevant_review_ids": ["r1"]})
        for i in range(1, 26)
    ]
    dup_q_file = tmp_path / "dup_q.jsonl"
    dup_q_file.write_text("\n".join(dup_q_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question"):
        load_and_validate_questions(dup_q_file, {f"r{i}" for i in range(1, 26)})

    # End-to-end eval run using production retrieve(k=3) without Gemini.
    # For FakeEmbedder: "soft fabric color" uniquely matches r1 (dist 0.0) in top 3.
    # Make q01..q15 target r1 (hit), q16..q25 target r25 (miss -> 15/25 = 60.0%).
    valid_lines = [
        json.dumps(
            {
                "question_id": f"q{i:02d}",
                "question": f"soft fabric color check {i}",
                "relevant_review_ids": ["r1" if i <= 15 else "r25"],
            }
        )
        for i in range(1, 26)
    ]
    valid_file = tmp_path / "valid_questions.jsonl"
    valid_file.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    results_csv = tmp_path / "results.csv"
    summary_json = tmp_path / "summary.json"
    summary = run_evaluation(
        questions_path=valid_file,
        db_path=temp_db,
        persist_dir=chroma_dir,
        embedder=embedder,
        results_csv_path=results_csv,
        summary_json_path=summary_json,
    )

    assert summary["total_questions"] == 25
    assert summary["k"] == 3
    assert summary["hits"] == 15
    assert summary["misses"] == 10
    assert summary["hit_at_3"] == 60.0
    assert summary["model_id"] == "mock/embedder"
    assert len(summary["dataset_fingerprint"]) == 64
    assert len(summary["index_fingerprint"]) == 64
    assert summary_json.is_file()

    with results_csv.open("r", encoding="utf-8") as handle:
        exported_rows = list(csv.DictReader(handle))
    assert len(exported_rows) == 25
    assert set(exported_rows[0].keys()) == {
        "question_id",
        "question",
        "relevant_review_ids",
        "retrieved_review_ids",
        "distances",
        "hit",
        "latency_ms",
    }
    assert sum(int(r["hit"]) for r in exported_rows) == 15


def test_session_isolation_empty_start_and_non_destructive_reset(
    temp_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Populate the default dataset first.
    import_reviews_csv(FIXTURE_CSV, temp_db, replace=True)
    assert count_reviews(temp_db) == 3

    with TestClient(main_module.app) as client:
        # New session A starts completely empty (does not see default dataset).
        h_a = {"X-Session-Id": "session_alpha_001"}
        assert client.get("/api/health", headers=h_a).json()["review_count"] == 0
        assert client.get("/api/analytics", headers=h_a).json()["total_reviews"] == 0
        assert client.get("/api/index/status", headers=h_a).json()["exists"] is False

        # Analysis, index build, and ask are blocked until valid CSV import.
        assert client.post("/api/analysis/start", headers=h_a).status_code == 400
        assert client.post("/api/index/build", headers=h_a).status_code == 400
        assert client.post("/api/ask", json={"question": "fabric?"}, headers=h_a).status_code == 400

        # Import into session A.
        with FIXTURE_CSV.open("rb") as handle:
            imp = client.post(
                "/api/reviews/import",
                headers=h_a,
                files={"file": ("synthetic_reviews.csv", handle, "text/csv")},
                data={"replace": "true"},
            )
        assert imp.status_code == 200 and imp.json()["accepted"] == 3
        assert client.get("/api/health", headers=h_a).json()["review_count"] == 3

        # Rotating to a fresh session B (Reset Dataset) starts empty again without deleting session A or default DB.
        h_b = {"X-Session-Id": "session_beta_002"}
        assert client.get("/api/health", headers=h_b).json()["review_count"] == 0
        assert client.get("/api/health", headers=h_a).json()["review_count"] == 3
        assert count_reviews(temp_db) == 3

        # Invalid session ID is rejected to prevent path traversal.
        assert client.get("/api/health", headers={"X-Session-Id": "../escape"}).status_code == 400


def test_common_csv_column_aliases_preserve_validation(temp_db: Path) -> None:
    alias_csv = (
        "id,product,review,stars,date\n"
        "a1,p10,Soft and comfortable,5,2026-02-01\n"
        "a2,p10,   ,4,2026-02-02\n"
        "a3,p10,Bad star score,6,2026-02-03\n"
        "a4,p10,Soft and comfortable,5,2026-02-04\n"
    ).encode("utf-8")

    report = import_reviews_csv(alias_csv, temp_db, replace=True)
    assert report["total_rows"] == 4
    assert report["accepted"] == 1
    assert report["rejected"] == 3
    assert report["rejected_breakdown"] == {
        "blank_text": 1,
        "missing_product_id": 0,
        "invalid_rating": 1,
        "duplicate_pair": 1,
        "duplicate_id": 0,
    }


def test_date_normalization_and_trends_endpoint(
    temp_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dated_csv = (
        "review_id,product_id,review_text,rating,review_date\n"
        "t1,p1,Great soft shirt,5,2026-01-10\n"
        "t2,p1,Runs small and tight,2,2026-01-14\n"
        "t3,p2,Average everyday fit,3,invalid-date\n"
    ).encode("utf-8")

    report = import_reviews_csv(dated_csv, temp_db, replace=True)
    assert report["accepted"] == 3  # invalid optional date does not drop valid review

    monkeypatch.setattr(main_module, "get_sentiment_analyzer", lambda: FakeAnalyzer(model_id="mock/sentiment"))
    with TestClient(main_module.app) as client:
        client.post("/api/analysis/start")
        assert main_module.job_manager.wait(timeout=5)["status"] == "completed"

        trends = client.get("/api/trends").json()
        assert trends == [
            {"period": "2026-01-10", "positive": 1, "neutral": 0, "negative": 0},
            {"period": "2026-01-14", "positive": 0, "neutral": 0, "negative": 1},
        ]

        # Product with only invalid date yields empty trends.
        assert client.get("/api/trends", params={"product_id": "p2"}).json() == []

        # Analytics payload also includes trends consistently.
        assert client.get("/api/analytics").json()["trends"] == trends
