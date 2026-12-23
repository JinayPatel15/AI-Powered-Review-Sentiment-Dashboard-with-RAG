from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

LABELS = ["negative", "neutral", "positive"]
DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "sentiment_labels.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _load_labeled_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise ValueError(f"Sentiment label file not found: {csv_path}")

    rows: list[dict[str, str]] = []
    # utf-8-sig strips BOMs emitted by spreadsheet tools.
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV file is empty or missing headers.")

        norm_map = {str(h).strip().lower(): h for h in reader.fieldnames if h is not None}
        if not {"review_text", "true_label"}.issubset(norm_map.keys()):
            raise ValueError("CSV must contain columns: review_text, true_label (and optional review_id).")

        text_col = norm_map["review_text"]
        label_col = norm_map["true_label"]
        id_col = norm_map.get("review_id")

        for idx, raw in enumerate(reader, start=1):
            text = str(raw.get(text_col) or "").strip()
            label = str(raw.get(label_col) or "").strip().lower()
            if not text and not label:
                continue
            if not text:
                raise ValueError(f"Row {idx}: review_text is empty.")
            if label not in LABELS:
                raise ValueError(
                    f"Row {idx}: invalid true_label '{label}'. Expected one of: {', '.join(LABELS)}."
                )
            rid = str(raw.get(id_col) or "").strip() if id_col else ""
            rows.append(
                {
                    "review_id": rid or f"row_{idx}",
                    "review_text": text,
                    "true_label": label,
                }
            )

    if not rows:
        raise ValueError(
            f"No labeled rows found in {csv_path}. Add manually labeled reviews before running sentiment evaluation."
        )
    return rows


def _save_charts(
    out_dir: Path,
    accuracy: float,
    macro_p: float,
    macro_r: float,
    macro_f1: float,
    cm,
) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplcache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("#F7F6F2")

    names = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)"]
    values = [accuracy, macro_p, macro_r, macro_f1]
    colors = ["#252822", "#647653", "#8C8B82", "#C47B63"]
    bars = ax1.bar(names, values, color=colors, width=0.58)
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Sentiment Metrics", fontsize=12, fontweight="bold", color="#252822")
    ax1.set_ylabel("Score (0–1)", color="#5E6158")
    ax1.set_facecolor("#FFFFFF")
    ax1.grid(axis="y", linestyle="--", color="#E4E2D9", alpha=0.8)
    ax1.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#252822",
        )

    im = ax2.imshow(cm, cmap="YlGn")
    ax2.set_title("Confusion Matrix", fontsize=12, fontweight="bold", color="#252822")
    ax2.set_xticks(range(len(LABELS)), labels=LABELS)
    ax2.set_yticks(range(len(LABELS)), labels=LABELS)
    ax2.set_xlabel("Predicted", color="#5E6158")
    ax2.set_ylabel("Actual", color="#5E6158")
    max_val = int(cm.max()) if cm.size else 0
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            val = int(cm[i, j])
            txt_color = "#FFFFFF" if max_val > 0 and val > max_val * 0.55 else "#252822"
            ax2.text(j, i, str(val), ha="center", va="center", fontsize=11, fontweight="bold", color=txt_color)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    chart_path = out_dir / "sentiment_charts.png"
    fig.savefig(chart_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return chart_path


def run_sentiment_eval(
    input_csv: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_id: str | None = None,
    batch_size: int = 32,
) -> dict[str, object]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    from app.config import get_settings
    from app.sentiment import SentimentAnalyzer

    rows = _load_labeled_rows(input_csv)
    settings = get_settings()
    chosen_model = model_id or settings.sentiment_model_id
    analyzer = SentimentAnalyzer(chosen_model)

    texts = [r["review_text"] for r in rows]
    preds = analyzer.predict_batch(texts, internal_batch_size=max(1, batch_size))
    y_true = [r["true_label"] for r in rows]
    y_pred = [p.label for p in preds]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = output_dir / "sentiment_metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "label", "precision", "recall", "f1_score", "support", "accuracy"])
        writer.writerow(
            ["macro", "all", f"{macro_p:.4f}", f"{macro_r:.4f}", f"{macro_f1:.4f}", len(rows), f"{accuracy:.4f}"]
        )
        for lbl, p, r, f1, sup in zip(LABELS, per_p, per_r, per_f1, per_sup):
            writer.writerow(["class", lbl, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", int(sup), ""])

    cm_csv = output_dir / "sentiment_confusion_matrix.csv"
    with cm_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *LABELS])
        for lbl, row_vals in zip(LABELS, cm.tolist()):
            writer.writerow([lbl, *row_vals])

    preds_csv = output_dir / "sentiment_predictions.csv"
    with preds_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", "true_label", "predicted_label", "confidence", "correct", "review_text"])
        for row, pred in zip(rows, preds):
            writer.writerow(
                [
                    row["review_id"],
                    row["true_label"],
                    pred.label,
                    f"{pred.confidence:.6f}",
                    int(row["true_label"] == pred.label),
                    row["review_text"],
                ]
            )

    chart_path = _save_charts(output_dir, accuracy, float(macro_p), float(macro_r), float(macro_f1), cm)
    return {
        "model_id": chosen_model,
        "samples": len(rows),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "metrics_csv": str(metrics_csv),
        "confusion_matrix_csv": str(cm_csv),
        "predictions_csv": str(preds_csv),
        "chart_path": str(chart_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate sentiment model on manually labeled reviews.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    try:
        summary = run_sentiment_eval(args.input.resolve(), args.output_dir.resolve(), batch_size=args.batch_size)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
