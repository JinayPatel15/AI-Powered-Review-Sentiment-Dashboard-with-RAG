from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation.perf_eval import DEFAULT_SIZES, run_perf_eval
from evaluation.rag_eval import run_rag_eval
from evaluation.sentiment_eval import run_sentiment_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run standalone evaluation modules.")
    parser.add_argument("--sentiment", action="store_true", help="Run sentiment evaluation")
    parser.add_argument("--rag", action="store_true", help="Run lightweight RAG evaluation")
    parser.add_argument("--perf", action="store_true", help="Run performance benchmark")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args(argv)

    run_all = not (args.sentiment or args.rag or args.perf)
    out = args.output_dir.resolve()
    exit_code = 0

    if run_all or args.sentiment:
        try:
            print("SENTIMENT:", run_sentiment_eval(output_dir=out))
        except Exception as exc:
            print(f"SENTIMENT SKIPPED/ERROR: {exc}", file=sys.stderr)
            exit_code = 1

    if run_all or args.rag:
        try:
            print("RAG:", run_rag_eval(output_dir=out))
        except Exception as exc:
            print(f"RAG SKIPPED/ERROR: {exc}", file=sys.stderr)
            exit_code = 1

    if run_all or args.perf:
        try:
            print("PERF:", run_perf_eval(sizes=DEFAULT_SIZES, output_dir=out))
        except Exception as exc:
            print(f"PERF ERROR: {exc}", file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
