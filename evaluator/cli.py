"""CLI entry point for parse-eval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapter import ADAPTERS
from .runner import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="parse-eval",
        description="Evaluate PDF parser output against annotated ground truth.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("corpus"),
        help="Directory containing PDF files (default: corpus/)",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("annotations"),
        help="Directory containing YAML annotations (default: annotations/)",
    )
    parser.add_argument(
        "--adapter",
        choices=list(ADAPTERS.keys()),
        default="json",
        help="Parser adapter to use (default: json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Output directory for results (default: results/)",
    )

    args = parser.parse_args()

    if not args.corpus.is_dir():
        print(f"Error: Corpus directory not found: {args.corpus}", file=sys.stderr)
        sys.exit(1)

    if not args.annotations.is_dir():
        print(f"Error: Annotations directory not found: {args.annotations}", file=sys.stderr)
        sys.exit(1)

    run_evaluation(
        corpus_dir=args.corpus,
        annotations_dir=args.annotations,
        adapter_name=args.adapter,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
