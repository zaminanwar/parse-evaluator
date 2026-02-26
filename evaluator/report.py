"""Report generator.

Produces human-readable scorecards from evaluation metrics.
Outputs to terminal (with color) or plain text file.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .metrics import CorpusScore, DocumentScore


def _bar(score: float, width: int = 20) -> str:
    """Render a score as a filled/empty bar."""
    filled = round(score * width)
    return "\u2588" * filled + "\u2591" * (width - filled)


def _pct(score: float) -> str:
    return f"{score * 100:.0f}%"


def format_document_line(ds: DocumentScore, name_width: int = 35) -> str:
    """Format a single document score as a one-liner."""
    name = ds.document_name[:name_width].ljust(name_width)
    bar = _bar(ds.overall, width=10)
    overall = _pct(ds.overall).rjust(4)

    dims = "  ".join(
        f"{dim[:3]}:{_pct(ds.dimensions[dim].score)}"
        for dim in ["headings", "tables", "lists", "figures"]
        if dim in ds.dimensions
    )

    return f"  {name}  {bar}  {overall}  {dims}"


def format_scorecard(corpus: CorpusScore) -> str:
    """Format a full corpus evaluation scorecard as a string."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("PARSE EVALUATOR - CORPUS SCORECARD")
    lines.append(f"Run: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("=" * 80)
    lines.append("")

    # Overall score
    lines.append(f"Overall Score:  {_bar(corpus.overall, 30)}  {_pct(corpus.overall)}")
    lines.append("")

    # Per-dimension averages
    lines.append("Per-Dimension Averages:")
    for dim in ["headings", "tables", "lists", "figures"]:
        if dim in corpus.per_dimension:
            score = corpus.per_dimension[dim]
            lines.append(f"  {dim.capitalize():12s}  {_bar(score, 20)}  {_pct(score)}")
    lines.append("")

    # Per-document breakdown
    lines.append("-" * 80)
    lines.append("Per-Document Breakdown (worst first):")
    lines.append("-" * 80)
    for ds in corpus.per_document:
        lines.append(format_document_line(ds))

        # Show dimension details for documents scoring below 80%
        if ds.overall < 0.8:
            for dim_name, dim_score in ds.dimensions.items():
                if dim_score.n_expected > 0:
                    lines.append(f"    {dim_name}: {dim_score.detail}")
    lines.append("")

    # Worst failures
    if corpus.worst_failures:
        lines.append("-" * 80)
        lines.append("Top Failures:")
        lines.append("-" * 80)
        for i, failure in enumerate(corpus.worst_failures, 1):
            lines.append(f"  {i:2d}. {failure}")
        lines.append("")

    lines.append("=" * 80)
    return "\n".join(lines)


def save_scorecard(corpus: CorpusScore, output_dir: Path) -> tuple[Path, Path]:
    """Save scorecard as both text and JSON.

    Returns (text_path, json_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Text report
    text_path = output_dir / f"scorecard_{timestamp}.txt"
    text_path.write_text(format_scorecard(corpus))

    # JSON report (machine-readable, for tracking scores over time)
    json_data = {
        "timestamp": timestamp,
        "overall": corpus.overall,
        "per_dimension": corpus.per_dimension,
        "per_document": [
            {
                "name": ds.document_name,
                "overall": ds.overall,
                "dimensions": {
                    k: {"score": v.score, "detail": v.detail}
                    for k, v in ds.dimensions.items()
                },
                "failures": ds.failures,
            }
            for ds in corpus.per_document
        ],
        "worst_failures": corpus.worst_failures,
    }
    json_path = output_dir / f"scorecard_{timestamp}.json"
    json_path.write_text(json.dumps(json_data, indent=2))

    return text_path, json_path
