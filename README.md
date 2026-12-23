# ReviewPulse

## Overview

ReviewPulse is a local full-stack web application for analyzing customer reviews. Users can upload a CSV file of reviews, classify sentiment using a pretrained Transformer model, explore summary charts, and ask natural-language questions backed by retrieved review excerpts.

## Key Features

- CSV import with validation, deduplication, date parsing, common column aliases, and a Sample CSV download
- Session-isolated storage so each new session starts empty without deleting previously saved datasets
- Batch sentiment classification (`positive`, `neutral`, `negative`) with progress tracking and Reset Dataset support
- Automatic semantic indexing and cited Q&A backed by retrieved review excerpts
- Interactive dashboard showing totals, sentiment percentages, trends over time, sentiment split, and product breakdown
- Standalone evaluation module for sentiment metrics, lightweight RAG retrieval metrics, and scaling checks

## Technology Stack

- **Backend**: Python 3.11, FastAPI, SQLite, pandas
- **Machine Learning**: PyTorch (MPS/CPU), Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`), Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Search & Generation**: ChromaDB (cosine distance), Google GenAI (`google-genai`, Gemini)
- **Frontend**: React 18, Vite, Tailwind CSS, Radix UI, Recharts, Framer Motion

## How It Works

1. Start a new session in the dashboard and upload a CSV file (or download the Sample CSV).
2. The backend validates, deduplicates, and stores the reviews in SQLite, then automatically builds a ChromaDB vector index.
3. Click **Analyze** to run batched sentiment inference and reveal KPI metrics, trend charts, sentiment split, and product rankings.
4. Use the **Ask** panel to retrieve the most relevant reviews and, when `GEMINI_API_KEY` is configured, generate an answer referencing those excerpts.

## Installation and Setup

### Prerequisites

- Python 3.11+
- Node.js 18+

### 1. Environment

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` if you want generated answers in the Ask panel. Without it, the app returns retrieved review excerpts only.

### 2. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Once models are cached locally, run with offline mode to skip Hub checks on startup:

```bash
HF_HUB_OFFLINE=1 uvicorn app.main:app --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. The Vite dev server proxies `/api` requests to `http://127.0.0.1:8000`.

### Tests

Run backend tests:

```bash
cd backend
.venv/bin/python -m pytest -v
```

Run frontend production build:

```bash
cd frontend
npm run build
```

## Performance Highlights

- `68.23%` inference time reduction on 300 benchmark reviews (from `3.467 s` to `1.101 s`, mean of 3 uncached runs)
- `3.15x` throughput improvement (`86.54` to `272.41 reviews/sec`) using Apple Silicon MPS, length-sorted batching, and `torch.inference_mode()`
- Identical predicted labels across all `300` benchmark reviews (`300/300` agreement)

## Limitations

- Designed for local use without authentication; background job status is stored in memory.
- The sentiment model was trained on Twitter data, so nuanced or mixed product reviews may be misclassified.
- Generated answers depend on `GEMINI_API_KEY` and may still contain inaccuracies or incomplete synthesis despite citation validation; faithfulness is not guaranteed.
- Retrieval searches all indexed reviews in the current session rather than filtering by product, and plain bi-encoder search can miss relevant reviews in larger collections.
