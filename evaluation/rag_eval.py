from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "rag_qa_dataset.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "with", "about", "what", "which", "who", "how", "do", "does", "any",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in TOKEN_PATTERN.findall(text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    }


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, float(dot)))


def _load_qa_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"RAG QA dataset not found: {path}")

    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: each entry must be a JSON object.")

        qid = str(obj.get("question_id") or f"q{line_no:02d}").strip()
        question = str(obj.get("question") or "").strip()
        ground_truth = str(obj.get("ground_truth") or "").strip()
        raw_rel = obj.get("relevant_review_ids")
        rel_ids = (
            [str(item).strip() for item in raw_rel if str(item).strip()]
            if isinstance(raw_rel, list)
            else []
        )

        if not question and not ground_truth:
            continue
        if not question or not ground_truth:
            raise ValueError(f"Line {line_no} ({qid}): both 'question' and 'ground_truth' are required.")
        rows.append(
            {
                "question_id": qid,
                "question": question,
                "ground_truth": ground_truth,
                "relevant_review_ids": rel_ids,
            }
        )

    if not rows:
        raise ValueError(
            f"No labeled QA pairs found in {path}. Add reference question/ground_truth pairs before running RAG evaluation."
        )
    return rows


def _save_chart(out_dir: Path, summary: dict[str, float | None]) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplcache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_specs = [
        ("faithfulness", "Faithfulness", "#647653"),
        ("answer_relevancy", "Answer\nRelevancy", "#252822"),
        ("context_precision", "Context\nPrecision", "#8C8B82"),
        ("context_recall", "Context\nRecall", "#C47B63"),
    ]
    labels = [lbl for _, lbl, _ in metric_specs]
    values = [float(summary[k]) if summary[k] is not None else 0.0 for k, _, _ in metric_specs]
    colors = [
        c if summary[k] is not None else "#E4E2D9"
        for k, _, c in metric_specs
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    fig.patch.set_facecolor("#F7F6F2")
    ax.set_facecolor("#FFFFFF")
    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0–1)", color="#5E6158")
    ax.set_title("RAG Evaluation Metrics (Lightweight)", fontsize=12, fontweight="bold", color="#252822")
    ax.grid(axis="y", linestyle="--", color="#E4E2D9", alpha=0.8)
    ax.set_axisbelow(True)
    for bar, (key, _, _) in zip(bars, metric_specs):
        val = summary[key]
        label_txt = f"{val:.3f}" if val is not None else "N/A"
        y_pos = (val + 0.02) if val is not None else 0.04
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9,
            color="#252822",
        )

    fig.tight_layout()
    chart_path = out_dir / "rag_charts.png"
    fig.savefig(chart_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return chart_path


def _mean_or_none(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def run_rag_eval(
    input_jsonl: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """Evaluate RAG using lightweight, dependency-free metrics (avoids RAGAS conflicts)."""
    from app.config import get_settings
    from app.qa import answer_question
    from app.rag import (
        IndexNotBuiltError,
        IndexStaleError,
        SentenceTransformerEmbedder,
        retrieve,
    )

    rows = _load_qa_dataset(input_jsonl)
    settings = get_settings()
    target_db = db_path or settings.database_path
    target_chroma = chroma_dir or settings.chroma_persist_dir

    if not target_db.is_file():
        raise ValueError(f"Database not found: {target_db}. Import a dataset and build the index first.")

    embedder = SentenceTransformerEmbedder(settings.embedding_model_id)
    has_api_key = bool(settings.gemini_api_key)

    per_row: list[dict[str, Any]] = []
    faithfulness_vals: list[float] = []
    relevancy_vals: list[float] = []
    precision_vals: list[float] = []
    recall_vals: list[float] = []

    for row in rows:
        try:
            evidence = retrieve(
                question=row["question"],
                db_path=target_db,
                persist_dir=target_chroma,
                embedder=embedder,
                k=max(1, k),
            )
        except (IndexNotBuiltError, IndexStaleError) as exc:
            raise ValueError(str(exc)) from exc

        contexts = [str(item["excerpt"]) for item in evidence]
        retrieved_ids = [str(item["review_id"]) for item in evidence]
        gt_tokens = _content_tokens(row["ground_truth"])
        ctx_token_sets = [_content_tokens(ctx) for ctx in contexts]
        union_ctx_tokens = set().union(*ctx_token_sets) if ctx_token_sets else set()

        # Context precision: fraction of retrieved chunks relevant to ground_truth (or labeled IDs).
        rel_set = set(row["relevant_review_ids"])
        if rel_set and retrieved_ids:
            ctx_precision = sum(1 for rid in retrieved_ids if rid in rel_set) / len(retrieved_ids)
            ctx_recall = sum(1 for rid in rel_set if rid in set(retrieved_ids)) / len(rel_set)
        elif gt_tokens and ctx_token_sets:
            relevant_chunks = sum(1 for cts in ctx_token_sets if len(cts & gt_tokens) > 0)
            ctx_precision = relevant_chunks / len(ctx_token_sets)
            ctx_recall = len(gt_tokens & union_ctx_tokens) / len(gt_tokens)
        else:
            ctx_precision = 0.0
            ctx_recall = 0.0

        precision_vals.append(ctx_precision)
        recall_vals.append(ctx_recall)

        answer_text = ""
        answer_status = "no_api_key"
        faithfulness: float | None = None
        answer_relevancy: float | None = None

        if has_api_key:
            qa_res = answer_question(
                question=row["question"],
                evidence=evidence,
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            answer_status = str(qa_res.get("status") or "unknown")
            answer_text = str(qa_res.get("answer") or "").strip()
            if answer_text:
                ans_tokens = _content_tokens(answer_text)
                if ans_tokens:
                    faithfulness = len(ans_tokens & union_ctx_tokens) / len(ans_tokens)
                    faithfulness_vals.append(faithfulness)
                vecs = embedder.embed_texts([row["question"], answer_text], batch_size=2)
                answer_relevancy = _cosine_similarity(vecs[0], vecs[1])
                relevancy_vals.append(answer_relevancy)

        per_row.append(
            {
                "question_id": row["question_id"],
                "question": row["question"],
                "answer_status": answer_status,
                "context_precision": round(ctx_precision, 4),
                "context_recall": round(ctx_recall, 4),
                "faithfulness": round(faithfulness, 4) if faithfulness is not None else "",
                "answer_relevancy": round(answer_relevancy, 4) if answer_relevancy is not None else "",
                "retrieved_review_ids": ";".join(retrieved_ids),
                "answer": answer_text,
                "ground_truth": row["ground_truth"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = output_dir / "rag_results.csv"
    with results_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_row[0].keys()))
        writer.writeheader()
        writer.writerows(per_row)

    summary: dict[str, float | None] = {
        "faithfulness": _mean_or_none(faithfulness_vals),
        "answer_relevancy": _mean_or_none(relevancy_vals),
        "context_precision": _mean_or_none(precision_vals),
        "context_recall": _mean_or_none(recall_vals),
    }

    summary_csv = output_dir / "rag_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "score", "samples"])
        for metric, score in summary.items():
            writer.writerow([metric, f"{score:.4f}" if score is not None else "N/A", len(rows)])

    chart_path = _save_chart(output_dir, summary)
    return {
        "samples": len(rows),
        "mode": "lightweight_full" if has_api_key else "lightweight_retrieval_only",
        **summary,
        "results_csv": str(results_csv),
        "summary_csv": str(summary_csv),
        "chart_path": str(chart_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with lightweight metrics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--chroma-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args(argv)

    try:
        summary = run_rag_eval(
            input_jsonl=args.input.resolve(),
            output_dir=args.output_dir.resolve(),
            db_path=args.db_path.resolve() if args.db_path else None,
            chroma_dir=args.chroma_dir.resolve() if args.chroma_dir else None,
            k=args.k,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
