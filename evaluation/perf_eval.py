from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_SIZES = (100, 500, 1000, 2500, 5000)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# Deterministic templates solely for throughput/memory scaling benchmarks (not accuracy labels).
BENCH_TEMPLATES = (
    ("Great fit and soft fabric! Held up well after washing.", 5),
    ("Nice color, though the material feels slightly thin for colder days.", 4),
    ("Runs a little small across the shoulders and shipping took longer than expected.", 2),
    ("Absolutely love this piece. Wore it all week and got compliments every day; seams stayed intact.", 5),
    ("Poor stitching tore after one wash. Disappointed with the durability.", 1),
    ("Comfortable everyday item, average quality for the price.", 3),
)

BENCH_QUERIES = (
    "soft fabric and fit",
    "shipping delays or packaging",
    "stitching durability issues",
    "color and thickness",
    "comfortable for daily wear",
)


def _build_temp_csv(size: int) -> bytes:
    lines = ["review_id,product_id,review_text,rating,review_date"]
    for i in range(size):
        text, rating = BENCH_TEMPLATES[i % len(BENCH_TEMPLATES)]
        day = (i % 28) + 1
        month = (i % 12) + 1
        lines.append(f'bench_{i:05d},prod_{i % 25},"{text} (item {i})",{rating},2026-{month:02d}-{day:02d}')
    return "\n".join(lines).encode("utf-8")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _save_charts(out_dir: Path, results: list[dict[str, Any]]) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplcache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [str(r["num_reviews"]) for r in results]
    sent_s = [r["sentiment_time_s"] for r in results]
    idx_s = [r["indexing_time_s"] for r in results]
    sent_rps = [r["sentiment_rps"] for r in results]
    idx_rps = [r["indexing_rps"] for r in results]
    query_ms = [r["query_latency_mean_ms"] for r in results]
    mem_mb = [r["rss_memory_mb"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.patch.set_facecolor("#F7F6F2")

    # 1. Inference & Indexing Time
    ax = axes[0, 0]
    ax.set_facecolor("#FFFFFF")
    x = range(len(sizes))
    w = 0.36
    ax.bar([i - w / 2 for i in x], sent_s, width=w, color="#647653", label="Sentiment Inference")
    ax.bar([i + w / 2 for i in x], idx_s, width=w, color="#C47B63", label="Index Build")
    ax.set_xticks(list(x), labels=sizes)
    ax.set_title("Total Time vs Dataset Size", fontsize=11, fontweight="bold", color="#252822")
    ax.set_ylabel("Seconds", color="#5E6158")
    ax.set_xlabel("Reviews", color="#5E6158")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", color="#E4E2D9")
    ax.set_axisbelow(True)

    # 2. Throughput (reviews / sec)
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    ax.plot(sizes, sent_rps, marker="o", color="#647653", linewidth=2, label="Sentiment (rev/s)")
    ax.plot(sizes, idx_rps, marker="s", color="#C47B63", linewidth=2, label="Indexing (rev/s)")
    ax.set_title("Throughput (Reviews / Second)", fontsize=11, fontweight="bold", color="#252822")
    ax.set_ylabel("Reviews / sec", color="#5E6158")
    ax.set_xlabel("Reviews", color="#5E6158")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", color="#E4E2D9")
    ax.set_axisbelow(True)

    # 3. Query Latency (ms)
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    ax.plot(sizes, query_ms, marker="o", color="#252822", linewidth=2)
    ax.set_title("Retrieval Query Latency (Mean)", fontsize=11, fontweight="bold", color="#252822")
    ax.set_ylabel("Milliseconds", color="#5E6158")
    ax.set_xlabel("Indexed Reviews", color="#5E6158")
    ax.grid(axis="y", linestyle="--", color="#E4E2D9")
    ax.set_axisbelow(True)

    # 4. Memory Usage (RSS MB)
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    ax.plot(sizes, mem_mb, marker="o", color="#8C8B82", linewidth=2)
    ax.set_title("Process Memory Usage (RSS)", fontsize=11, fontweight="bold", color="#252822")
    ax.set_ylabel("MB", color="#5E6158")
    ax.set_xlabel("Reviews", color="#5E6158")
    ax.grid(axis="y", linestyle="--", color="#E4E2D9")
    ax.set_axisbelow(True)

    fig.tight_layout()
    chart_path = out_dir / "performance_charts.png"
    fig.savefig(chart_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return chart_path


def run_perf_eval(
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    sentiment_batch_size: int = 32,
    embedding_batch_size: int = 64,
) -> dict[str, Any]:
    if not sizes or any(int(s) <= 0 for s in sizes):
        raise ValueError("All benchmark sizes must be positive integers.")
    import psutil

    from app.config import get_settings
    from app.importer import import_reviews_csv
    from app.rag import SentenceTransformerEmbedder, build_index, retrieve
    from app.sentiment import SentimentAnalyzer

    settings = get_settings()
    proc = psutil.Process(os.getpid())

    analyzer = SentimentAnalyzer(settings.sentiment_model_id)
    embedder = SentenceTransformerEmbedder(settings.embedding_model_id)

    # Warm both cached models once before timing dataset scales.
    _ = analyzer.predict_batch(["Warmup review text."])
    _ = embedder.embed_texts(["Warmup embedding text."], batch_size=1)

    results: list[dict[str, Any]] = []
    for size in sizes:
        csv_bytes = _build_temp_csv(size)
        texts = [f"{BENCH_TEMPLATES[i % len(BENCH_TEMPLATES)][0]} (item {i})" for i in range(size)]

        # 1. Sentiment inference timing
        t0 = time.perf_counter()
        _ = analyzer.predict_batch(texts, internal_batch_size=sentiment_batch_size)
        sent_s = max(time.perf_counter() - t0, 1e-6)
        sent_rps = size / sent_s

        # 2. Import + ChromaDB indexing + retrieval latency in isolated temp dir
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "bench.db"
            chroma_dir = tmp / "chroma"
            import_reviews_csv(csv_bytes, db_path, replace=True)

            t0 = time.perf_counter()
            build_index(db_path, chroma_dir, embedder=embedder, batch_size=embedding_batch_size)
            idx_s = max(time.perf_counter() - t0, 1e-6)
            idx_rps = size / idx_s

            query_latencies_ms: list[float] = []
            for q in BENCH_QUERIES:
                tq = time.perf_counter()
                _ = retrieve(q, db_path=db_path, persist_dir=chroma_dir, embedder=embedder, k=3)
                query_latencies_ms.append((time.perf_counter() - tq) * 1000.0)

        rss_mb = proc.memory_info().rss / (1024 * 1024)
        row = {
            "num_reviews": size,
            "sentiment_device": analyzer.device_name,
            "embedding_device": embedder.device_name,
            "sentiment_time_s": round(sent_s, 3),
            "sentiment_rps": round(sent_rps, 2),
            "indexing_time_s": round(idx_s, 3),
            "indexing_rps": round(idx_rps, 2),
            "query_latency_mean_ms": round(sum(query_latencies_ms) / len(query_latencies_ms), 2),
            "query_latency_p95_ms": round(_percentile(query_latencies_ms, 95), 2),
            "rss_memory_mb": round(rss_mb, 1),
        }
        results.append(row)
        print(row, flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "performance_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    chart_path = _save_charts(output_dir, results)
    return {
        "sizes": list(sizes),
        "results_csv": str(csv_path),
        "chart_path": str(chart_path),
        "rows": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark sentiment, indexing, query latency, and memory.")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Dataset sizes to benchmark (default: 100 500 1000 2500 5000)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    try:
        run_perf_eval(sizes=tuple(args.sizes), output_dir=args.output_dir.resolve())
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
