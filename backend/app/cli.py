from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.importer import import_reviews_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local review analytics CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="Import reviews from a CSV file")
    import_parser.add_argument("csv_path", type=Path, help="Path to CSV file")
    import_parser.add_argument(
        "--replace",
        action="store_true",
        help="Explicitly replace the existing dataset in a single transaction",
    )
    import_parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional override for SQLite database path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "import":
        if not args.csv_path.is_file():
            print(f"Error: CSV file not found: {args.csv_path}", file=sys.stderr)
            return 1
        db_path = args.db_path.resolve() if args.db_path else get_settings().database_path
        try:
            report = import_reviews_csv(args.csv_path, db_path=db_path, replace=args.replace)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
