# AI-Powered Review Sentiment Dashboard with RAG

Local full-stack review analytics dashboard combining **RoBERTa sentiment analysis** (with Apple Silicon MPS acceleration), **session-isolated SQLite + ChromaDB**, **semantic retrieval**, and **cited Gemini Q&A** inside a minimal React dashboard.

## Features

- **Flexible CSV Import** — Maps canonical headers (`review_id`, `product_id`, `review_text`, `rating`, optional `review_date`), clothing-dataset headers (`Review Text`, `Clothing ID`, `Rating`), and common aliases (`review`, `text`, `product`, `stars`, `date`, `id`). Includes deterministic SHA-256 IDs, strict validation (`1–5` ratings, non-blank text, deduplication), date normalization, atomic transactional replace, and a **Sample CSV** download button.
- **Session Isolation & Clean Start** — Each browser session gets an isolated SQLite DB and ChromaDB index via `X-Session-Id` without deleting previously saved datasets. **Reset Dataset** starts a fresh session cleanly.
- **Fast Sentiment Analysis** — Lazy-loaded `cardiffnlp/twitter-roberta-base-sentiment-latest` with local-cache fast loading, length-sorted micro-batching, `torch.inference_mode()`, MPS auto-selection (CPU fallback), single background job tracking, live throughput (`rev/s`), and skip-unchanged logic.
- **Automatic RAG Indexing & Cited Q&A** — Automatically builds a persistent cosine ChromaDB index (`sentence-transformers/all-MiniLM-L6-v2`, normalized embeddings, token-limit chunking, batched upserts) right after CSV upload. `POST /api/ask` grounds answers strictly in retrieved review evidence, validates citations, and returns explicit fallback statuses (`no_api_key`, `insufficient_evidence`, `generation_failed`).
- **Minimal SaaS Dashboard** — Warm light interface (`Manrope`, `DM Sans`, `IBM Plex Mono`) with KPI cards, adaptive Sentiment Trends (`day`/`month`/`quarter`), Sentiment donut, interactive Products breakdown, clickable `[1]`/`[2]` citation badges, collapsible Sources, and last-5-questions history.
- **Standalone Evaluation Module (`evaluation/`)** — Sentiment evaluation (accuracy, precision, recall, macro F1, confusion matrix), lightweight RAG evaluation (context precision/recall + optional faithfulness/answer relevancy), and `100–5000` review performance benchmarking with CSV and PNG chart exports.

## Architecture

```text
frontend/      React 18 + Vite + Tailwind CSS + Radix UI + Recharts + Framer Motion
backend/       FastAPI + SQLite + pandas + Transformers/PyTorch + ChromaDB + google-genai
eval/          25-question Hit@3 template and CLI (python -m app.eval)
evaluation/    Standalone sentiment, lightweight RAG, and scaling evaluation scripts + charts
```

## Setup

### 1. Environment Variables

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_PATH` | `./data/reviews.db` | SQLite database path |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `SENTIMENT_MODEL_ID` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment model |
| `SENTIMENT_BATCH_SIZE` | `32` | Sentiment batch size |
| `INFERENCE_DEVICE` | `auto` | `auto`, `mps`, or `cpu` |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Persistent ChromaDB folder |
| `EMBEDDING_MODEL_ID` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `EMBEDDING_BATCH_SIZE` | `64` | Embedding batch size |
| `GEMINI_API_KEY` | *(empty)* | Required for live answer generation in `/api/ask` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |

### 2. Backend (Python 3.11)

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Add `HF_HUB_OFFLINE=1` to skip Hugging Face Hub checks once models are cached locally.

### 3. Frontend (Node.js / Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/` (Vite proxies `/api` to `http://127.0.0.1:8000`). Use `VITE_USE_MOCK=true npm run dev` to preview with demo data.

## API Endpoints

- `GET /api/health` — Service/DB status, review count, and configured model IDs
- `POST /api/reviews/import` — Multipart CSV upload (`file`, `replace`)
- `POST /api/analysis/start` / `GET /api/analysis/status` — Start/poll background sentiment job
- `GET /api/analytics` — Pandas totals, ratings, sentiment percentages, trends, and product breakdown
- `GET /api/trends?product_id=` — Time-bucketed sentiment trends (`day`, `month`, or `quarter`)
- `GET /api/reviews` — Filtered, paginated reviews
- `GET /api/index/status` / `POST /api/index/build` — Persistent ChromaDB status and rebuild
- `POST /api/ask` — Grounded Q&A (`{"question": "...", "k": 3}`)

## Measured Evaluation Results

All numbers below were measured on the local environment (Apple Silicon MPS, cached models). **No fabricated scores.**

### Sentiment (300 balanced Amazon reviews — weak rating labels)
> Labels derived from ratings (`1–2` = negative, `3` = neutral, `4–5` = positive; `100` per class), **not** human-verified ground truth.

- **Accuracy**: `63.67%`
- **Macro F1**: `59.68%`
- **Macro Precision**: `63.01%`
- **Macro Recall**: `63.67%`

### RAG Retrieval (25 dataset-grounded questions vs. 34,624 indexed Amazon reviews / 34,848 chunks)
- **Hit@3**: `24.00%` (`6/25`)
- **Context Precision**: `8.00%`
- **Context Recall**: `24.00%`
- **Average Retrieval Latency**: `0.0737 s` (`73.7 ms`)
- **Faithfulness / Answer Relevancy**: `N/A` (`GEMINI_API_KEY` not configured)

### Inference Optimization (300 real Amazon reviews, uncached, mean of 3 runs)
- **Baseline** (`CPU`, `batch=16`, unsorted, `no_grad`): `3.467 s` (`86.54 rev/s`)
- **Optimized** (`MPS`, `batch=32`, length-sorted, `inference_mode`): `1.101 s` (`272.41 rev/s`)
- **Time Reduction**: **`68.23%`** (`300/300` identical predicted labels)

### Scaling Benchmark (`evaluation/outputs/performance_results.csv`, MPS)

| Reviews | Sentiment Time | Sentiment rev/s | Index Time | Index rev/s | Query Mean (p95) | RSS Memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100` | `0.402s` | `248.92` | `0.457s` | `218.72` | `102.79 ms` (`173.84`) | `643.1 MB` |
| `500` | `0.908s` | `550.80` | `0.251s` | `1,995.43` | `7.23 ms` (`9.74`) | `660.1 MB` |
| `1000` | `1.811s` | `552.22` | `0.518s` | `1,929.64` | `7.37 ms` (`8.37`) | `675.8 MB` |
| `2500` | `4.540s` | `550.60` | `1.465s` | `1,706.52` | `9.95 ms` (`12.66`) | `702.2 MB` |
| `5000` | `9.607s` | `520.46` | `2.866s` | `1,744.41` | `13.67 ms` (`17.97`) | `743.9 MB` |

## Testing & Evaluation Commands

```bash
# Backend unit/integration tests (14 tests)
cd backend && .venv/bin/python -m pytest -v

# Frontend production build
npm --prefix frontend run build

# Standalone evaluation scripts (from repo root)
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.sentiment_eval
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.rag_eval
HF_HUB_OFFLINE=1 backend/.venv/bin/python -m evaluation.perf_eval
```

## Notes & Limitations

- Local-only application (no authentication); SQLite and background job state are single-process.
- `cardiffnlp/twitter-roberta-base-sentiment-latest` was trained on Twitter data, so neutral/subtle e-commerce reviews reduce agreement with rating-based weak labels.
- Live Gemini generation in `POST /api/ask` requires `GEMINI_API_KEY` in `.env`.
- External datasets, `.env`, local SQLite DBs, Chroma vector files, virtualenvs, and `node_modules` are excluded via `.gitignore`.
