# Standalone Evaluation Module

Separate from `backend/app/` and `frontend/`; reuses existing production functions without modifying them.

## Structure
- `sentiment_eval.py` — Accuracy, macro/per-class precision, recall, F1, confusion matrix (`sentiment_metrics.csv`, `sentiment_confusion_matrix.csv`, `sentiment_predictions.csv`, `sentiment_charts.png`).
- `rag_eval.py` — Lightweight dependency-free RAG evaluation (`context_precision`, `context_recall`, plus `faithfulness` and `answer_relevancy` when `GEMINI_API_KEY` is set; avoids `ragas` conflicts with `huggingface-hub` and `google-genai`). Exports `rag_results.csv`, `rag_summary.csv`, `rag_charts.png`.
- `perf_eval.py` — Sentiment inference time, indexing time, retrieval latency, reviews/sec, and RSS memory for `100, 500, 1000, 2500, 5000` reviews (`performance_results.csv`, `performance_charts.png`).
- `run_all.py` — Runs `--sentiment`, `--rag`, `--perf` (works as `-m evaluation.run_all` or direct script).
- `data/sentiment_labels.csv` — Empty template (`review_id,review_text,true_label`).
- `data/rag_qa_dataset.jsonl` — Empty template (`question_id`, `question`, `ground_truth`, optional `relevant_review_ids`).

## Commands

```bash
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.perf_eval
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.sentiment_eval
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.rag_eval
```

All outputs (CSVs + PNG comparison charts) are written to `evaluation/outputs/`.
