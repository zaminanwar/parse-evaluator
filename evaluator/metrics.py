"""Metrics computation.

Takes ComparisonResults and computes per-dimension and aggregate scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .compare import ComparisonResult


@dataclass
class DimensionScore:
    """Score for a single evaluation dimension (headings, tables, etc.)."""

    name: str
    score: float  # 0.0 to 1.0
    detail: str  # human-readable explanation
    n_expected: int = 0
    n_matched: int = 0


@dataclass
class DocumentScore:
    """Aggregate score for a single document."""

    document_name: str
    overall: float  # weighted average of dimension scores
    dimensions: dict[str, DimensionScore] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


@dataclass
class CorpusScore:
    """Aggregate score across all documents in the corpus."""

    overall: float  # weighted average across documents
    per_document: list[DocumentScore] = field(default_factory=list)
    per_dimension: dict[str, float] = field(default_factory=dict)
    worst_failures: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-dimension scoring
# ---------------------------------------------------------------------------

# Weights for each sub-metric within a dimension
HEADING_WEIGHTS = {
    "detection": 0.5,   # did we find the heading at all?
    "level": 0.5,       # is the level correct?
}

TABLE_WEIGHTS = {
    "detection": 0.4,
    "structure": 0.3,   # row/col counts
    "content": 0.3,     # cell spot checks
}

LIST_WEIGHTS = {
    "detection": 0.4,
    "type": 0.3,
    "structure": 0.3,   # item count, nesting
}

FIGURE_WEIGHTS = {
    "detection": 0.5,
    "caption": 0.5,
}

# Weights for combining dimensions into an overall document score
DIMENSION_WEIGHTS = {
    "headings": 0.40,   # most important for Polarion
    "tables": 0.25,
    "lists": 0.20,
    "figures": 0.15,
}


def score_headings(result: ComparisonResult) -> DimensionScore:
    matches = result.heading_matches
    if not matches:
        return DimensionScore(
            name="headings", score=1.0,
            detail="No headings expected", n_expected=0, n_matched=0,
        )

    n_expected = len(matches)
    n_detected = sum(1 for m in matches if m.matched)
    n_level_correct = sum(1 for m in matches if m.matched and m.level_correct)

    detection_rate = n_detected / n_expected if n_expected > 0 else 1.0
    level_rate = n_level_correct / n_detected if n_detected > 0 else 0.0

    score = (
        HEADING_WEIGHTS["detection"] * detection_rate
        + HEADING_WEIGHTS["level"] * level_rate
    )

    detail_parts = [f"detected {n_detected}/{n_expected}"]
    if n_detected > 0:
        detail_parts.append(f"level correct {n_level_correct}/{n_detected}")
    if result.extra_headings:
        detail_parts.append(f"{len(result.extra_headings)} extra (false positives)")

    return DimensionScore(
        name="headings",
        score=score,
        detail=", ".join(detail_parts),
        n_expected=n_expected,
        n_matched=n_detected,
    )


def score_tables(result: ComparisonResult) -> DimensionScore:
    matches = result.table_matches
    if not matches:
        return DimensionScore(
            name="tables", score=1.0,
            detail="No tables expected", n_expected=0, n_matched=0,
        )

    n_expected = len(matches)
    n_detected = sum(1 for m in matches if m.matched)

    detection_rate = n_detected / n_expected if n_expected > 0 else 1.0

    # Structure: average of row_ok and col_ok across matched tables
    structure_scores = []
    for m in matches:
        if m.matched:
            s = (int(m.row_count_ok) + int(m.col_count_ok)) / 2
            structure_scores.append(s)
    structure_rate = (
        sum(structure_scores) / len(structure_scores)
        if structure_scores else 0.0
    )

    # Content: spot check pass rate
    all_checks = [c for m in matches for c in m.cell_spot_checks]
    content_rate = (
        sum(1 for c in all_checks if c.passed) / len(all_checks)
        if all_checks else 1.0  # no spot checks = pass
    )

    score = (
        TABLE_WEIGHTS["detection"] * detection_rate
        + TABLE_WEIGHTS["structure"] * structure_rate
        + TABLE_WEIGHTS["content"] * content_rate
    )

    detail = (
        f"detected {n_detected}/{n_expected}, "
        f"structure {structure_rate:.0%}, "
        f"content {content_rate:.0%}"
    )

    return DimensionScore(
        name="tables", score=score, detail=detail,
        n_expected=n_expected, n_matched=n_detected,
    )


def score_lists(result: ComparisonResult) -> DimensionScore:
    matches = result.list_matches
    if not matches:
        return DimensionScore(
            name="lists", score=1.0,
            detail="No lists expected", n_expected=0, n_matched=0,
        )

    n_expected = len(matches)
    n_detected = sum(1 for m in matches if m.matched)

    detection_rate = n_detected / n_expected if n_expected > 0 else 1.0

    type_scores = [int(m.type_correct) for m in matches if m.matched]
    type_rate = sum(type_scores) / len(type_scores) if type_scores else 0.0

    structure_scores = [
        (int(m.item_count_ok) + int(m.nesting_correct)) / 2
        for m in matches if m.matched
    ]
    structure_rate = (
        sum(structure_scores) / len(structure_scores)
        if structure_scores else 0.0
    )

    score = (
        LIST_WEIGHTS["detection"] * detection_rate
        + LIST_WEIGHTS["type"] * type_rate
        + LIST_WEIGHTS["structure"] * structure_rate
    )

    detail = (
        f"detected {n_detected}/{n_expected}, "
        f"type correct {sum(type_scores)}/{len(type_scores) if type_scores else 0}"
    )

    return DimensionScore(
        name="lists", score=score, detail=detail,
        n_expected=n_expected, n_matched=n_detected,
    )


def score_figures(result: ComparisonResult) -> DimensionScore:
    matches = result.figure_matches
    if not matches:
        return DimensionScore(
            name="figures", score=1.0,
            detail="No figures expected", n_expected=0, n_matched=0,
        )

    n_expected = len(matches)
    n_detected = sum(1 for m in matches if m.matched)

    detection_rate = n_detected / n_expected if n_expected > 0 else 1.0

    caption_scores = []
    for m in matches:
        if m.matched:
            caption_scores.append(
                (int(m.caption_found) + int(m.caption_correct)) / 2
            )
    caption_rate = (
        sum(caption_scores) / len(caption_scores)
        if caption_scores else 0.0
    )

    score = (
        FIGURE_WEIGHTS["detection"] * detection_rate
        + FIGURE_WEIGHTS["caption"] * caption_rate
    )

    detail = f"detected {n_detected}/{n_expected}"

    return DimensionScore(
        name="figures", score=score, detail=detail,
        n_expected=n_expected, n_matched=n_detected,
    )


# ---------------------------------------------------------------------------
# Document-level scoring
# ---------------------------------------------------------------------------


def score_document(
    result: ComparisonResult,
    frequency_weight: float = 1.0,
) -> DocumentScore:
    """Compute an overall score for a single document."""
    dimensions = {
        "headings": score_headings(result),
        "tables": score_tables(result),
        "lists": score_lists(result),
        "figures": score_figures(result),
    }

    # Weighted average across dimensions
    total_weight = 0.0
    weighted_sum = 0.0
    for dim_name, dim_score in dimensions.items():
        w = DIMENSION_WEIGHTS.get(dim_name, 0.25)
        weighted_sum += w * dim_score.score
        total_weight += w

    overall = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Collect failure descriptions
    failures: list[str] = []
    for m in result.heading_matches:
        if not m.matched:
            failures.append(
                f"Heading not detected: \"{m.expected_text}\" (level {m.expected_level})"
            )
        elif not m.level_correct:
            failures.append(
                f"Heading level wrong: \"{m.expected_text}\" "
                f"expected H{m.expected_level}, got H{m.parsed_level}"
            )

    for i, m in enumerate(result.table_matches):
        if not m.matched:
            failures.append(
                f"Table not detected (expected page {m.expected_page})"
            )
        for c in m.cell_spot_checks:
            if not c.passed:
                failures.append(
                    f"Table cell mismatch at ({c.row},{c.col}): "
                    f"expected '{c.expected_contains}', got '{c.actual_text}'"
                )

    for m in result.list_matches:
        if not m.matched:
            failures.append(
                f"List not detected (expected {m.expected_type} on page {m.expected_page})"
            )

    for m in result.figure_matches:
        if not m.matched:
            failures.append(
                f"Figure not detected (expected page {m.expected_page})"
            )

    return DocumentScore(
        document_name=result.document_name,
        overall=overall,
        dimensions=dimensions,
        failures=failures,
    )


# ---------------------------------------------------------------------------
# Corpus-level scoring
# ---------------------------------------------------------------------------


def score_corpus(
    results: list[ComparisonResult],
    frequency_weights: dict[str, float] | None = None,
) -> CorpusScore:
    """Compute aggregate scores across all documents.

    Args:
        results: Comparison results for each document.
        frequency_weights: Optional mapping of document_name -> weight.
            Higher weight = this document type is more common.
            Defaults to uniform weighting.
    """
    if not results:
        return CorpusScore(overall=0.0)

    weights = frequency_weights or {}
    doc_scores: list[DocumentScore] = []

    for result in results:
        w = weights.get(result.document_name, 1.0)
        ds = score_document(result, frequency_weight=w)
        doc_scores.append(ds)

    # Weighted overall
    total_weight = sum(weights.get(ds.document_name, 1.0) for ds in doc_scores)
    weighted_overall = sum(
        ds.overall * weights.get(ds.document_name, 1.0)
        for ds in doc_scores
    ) / total_weight if total_weight > 0 else 0.0

    # Per-dimension averages
    dim_names = ["headings", "tables", "lists", "figures"]
    per_dimension: dict[str, float] = {}
    for dim in dim_names:
        scores = [
            ds.dimensions[dim].score
            for ds in doc_scores
            if dim in ds.dimensions
        ]
        per_dimension[dim] = sum(scores) / len(scores) if scores else 0.0

    # Worst failures across corpus
    all_failures: list[str] = []
    for ds in doc_scores:
        for f in ds.failures:
            all_failures.append(f"{ds.document_name}: {f}")

    # Sort by document score (worst first) to surface worst failures
    doc_scores.sort(key=lambda ds: ds.overall)

    return CorpusScore(
        overall=weighted_overall,
        per_document=doc_scores,
        per_dimension=per_dimension,
        worst_failures=all_failures[:20],  # top 20 worst failures
    )
