# ReviewPulse

## Overview

ReviewPulse is a local full-stack web application for analyzing customer reviews. Users can upload a CSV file of reviews, classify sentiment using a pretrained Transformer model, explore summary charts, and ask natural-language questions grounded in retrieved review excerpts.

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
4. Use the **Ask** panel to retrieve the most relevant reviews and, when `GEMINI_API_KEY` is configured, generate a cited answer strictly from those excerpts.

## Installation and Setup

### Prerequisites

- Python 3.11+
- Node.js 18+

### 1. Environment

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` if you want live generated answers in the Ask panel. Without it, the app still returns retrieved review evidence.

### 2. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Once models are cached locally, you can prefix the uvicorn command with `HF_HUB_OFFLINE=1` to skip network checks on startup.

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. The Vite dev server proxies `/api` requests to `http://127.0.0.1:8000`.

### Tests

```bash
cd backend && .venv/bin/python -m pytest -v
npm --prefix frontend run build
```

## Performance Highlights

- Sentiment inference optimization (Apple Silicon MPS, length-sorted batching, `torch.inference_mode()`) reduced processing time on 300 real Amazon reviews from `3.467 s` (`86.54 reviews/sec`) to `1.101 s` (`272.41 reviews/sec`), a `68.23%` reduction with identical predicted labels.
- Tested scaling up to `5,000` reviews in the benchmark script (`520.46 reviews/sec` sentiment, `1,744.41 reviews/sec` indexing, `13.67 ms` mean retrieval latency).
- Successfully indexed `34,624` real Amazon reviews (`34,848` chunks) in ChromaDB.

## Limitations

- Designed for local use only; there is no user authentication and background job status is stored in memory.
- The sentiment model was trained on Twitter data, so nuanced or 3-star mixed product reviews may be misclassified (`63.67%` accuracy and `59.68%` macro F1 on 300 weak rating-derived Amazon review labels).
- Live answer generation requires a valid `GEMINI_API_KEY`; without it, faithfulness and answer relevancy metrics are not measured.
- Plain bi-encoder retrieval over large review collections has limited precision (`24.00%` Hit@3 across 25 grounded questions on `34,848` chunks) and searches all indexed reviews in the current session rather than filtering by product.
