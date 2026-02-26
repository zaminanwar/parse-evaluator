"""Comparison engine.

Compares a parsed document (from the parser) against a ground-truth
annotation (manually created) and produces detailed match results.

Uses fuzzy text matching so minor whitespace/punctuation differences
don't cause false negatives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import Figure, Heading, ListBlock, ParsedDocument, Table


# ---------------------------------------------------------------------------
# Text normalization for fuzzy matching
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, collapse whitespace, strip punctuation edges."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing punctuation like bullets, dashes, dots
    text = re.sub(r"^[\-\.\)\:\s]+", "", text)
    text = re.sub(r"[\-\.\)\:\s]+$", "", text)
    return text


def text_similarity(a: str, b: str) -> float:
    """Simple similarity score between two strings.

    Returns 1.0 for exact match, 0.0 for no overlap.
    Uses normalized token overlap (Jaccard on words).
    """
    a_norm = normalize_text(a)
    b_norm = normalize_text(b)

    if a_norm == b_norm:
        return 1.0

    # Check containment (one is substring of the other)
    if a_norm in b_norm or b_norm in a_norm:
        shorter = min(len(a_norm), len(b_norm))
        longer = max(len(a_norm), len(b_norm))
        if longer > 0:
            return shorter / longer
        return 0.0

    # Token-level Jaccard similarity
    tokens_a = set(a_norm.split())
    tokens_b = set(b_norm.split())
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# Match results
# ---------------------------------------------------------------------------

# Threshold above which we consider two texts to be a "match"
TEXT_MATCH_THRESHOLD = 0.6


@dataclass
class HeadingMatch:
    expected_text: str
    expected_level: int
    matched: bool = False
    parsed_text: str | None = None
    parsed_level: int | None = None
    text_similarity: float = 0.0
    level_correct: bool = False


@dataclass
class TableMatch:
    expected_page: int | None
    matched: bool = False
    row_count_ok: bool = False
    col_count_ok: bool = False
    header_detected: bool = False
    cell_spot_checks: list[CellCheck] = field(default_factory=list)


@dataclass
class CellCheck:
    row: int
    col: int
    expected_contains: str
    actual_text: str | None = None
    passed: bool = False


@dataclass
class ListMatch:
    expected_page: int | None
    expected_type: str
    matched: bool = False
    type_correct: bool = False
    item_count_ok: bool = False
    nesting_correct: bool = False


@dataclass
class FigureMatch:
    expected_page: int | None
    matched: bool = False
    caption_found: bool = False
    caption_correct: bool = False


@dataclass
class ComparisonResult:
    """Full comparison result for a single document."""

    document_name: str
    heading_matches: list[HeadingMatch] = field(default_factory=list)
    table_matches: list[TableMatch] = field(default_factory=list)
    list_matches: list[ListMatch] = field(default_factory=list)
    figure_matches: list[FigureMatch] = field(default_factory=list)
    # Headings the parser found that weren't in the annotation
    extra_headings: list[Heading] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------


def compare_headings(
    parsed: list[Heading], expected: list[Heading]
) -> tuple[list[HeadingMatch], list[Heading]]:
    """Match parsed headings against expected headings.

    Uses greedy sequential matching: for each expected heading, finds the
    best matching parsed heading that hasn't been matched yet.
    Returns (matches, extra_parsed_headings).
    """
    matches: list[HeadingMatch] = []
    used_indices: set[int] = set()

    for exp in expected:
        best_idx = -1
        best_sim = 0.0

        for i, parsed_h in enumerate(parsed):
            if i in used_indices:
                continue
            sim = text_similarity(exp.text, parsed_h.text)
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        match = HeadingMatch(
            expected_text=exp.text,
            expected_level=exp.level,
        )

        if best_idx >= 0 and best_sim >= TEXT_MATCH_THRESHOLD:
            used_indices.add(best_idx)
            p = parsed[best_idx]
            match.matched = True
            match.parsed_text = p.text
            match.parsed_level = p.level
            match.text_similarity = best_sim
            match.level_correct = p.level == exp.level

        matches.append(match)

    # Collect unmatched parsed headings (false positives / extras)
    extras = [h for i, h in enumerate(parsed) if i not in used_indices]

    return matches, extras


def compare_tables(
    parsed: list[Table], expected: list[dict],
) -> list[TableMatch]:
    """Match parsed tables against expected table annotations.

    Expected tables come from YAML annotations with fields:
    page, approx_rows, approx_cols, has_header, spot_checks.
    """
    matches: list[TableMatch] = []
    used_indices: set[int] = set()

    for exp in expected:
        exp_page = exp.get("page")
        match = TableMatch(expected_page=exp_page)

        # Find a parsed table on the same page (or closest match)
        best_idx = -1
        for i, pt in enumerate(parsed):
            if i in used_indices:
                continue
            if exp_page is not None and pt.page is not None:
                if pt.page == exp_page:
                    best_idx = i
                    break
            elif best_idx < 0:
                best_idx = i

        if best_idx >= 0:
            used_indices.add(best_idx)
            pt = parsed[best_idx]
            match.matched = True

            # Row/col counts: allow ±20% tolerance
            exp_rows = exp.get("approx_rows", 0)
            exp_cols = exp.get("approx_cols", 0)
            if exp_rows > 0:
                match.row_count_ok = abs(pt.rows - exp_rows) <= max(1, exp_rows * 0.2)
            if exp_cols > 0:
                match.col_count_ok = abs(pt.cols - exp_cols) <= max(1, exp_cols * 0.2)

            match.header_detected = pt.has_header == exp.get("has_header", False)

            # Spot check cells
            for sc in exp.get("spot_checks", []):
                check = CellCheck(
                    row=sc["row"],
                    col=sc["col"],
                    expected_contains=sc["contains"],
                )
                # Find matching cell in parsed table
                for cell in pt.cells:
                    if cell.row == sc["row"] and cell.col == sc["col"]:
                        check.actual_text = cell.text
                        check.passed = (
                            normalize_text(sc["contains"])
                            in normalize_text(cell.text)
                        )
                        break
                match.cell_spot_checks.append(check)

        matches.append(match)

    return matches


def compare_lists(
    parsed: list[ListBlock], expected: list[dict],
) -> list[ListMatch]:
    """Match parsed lists against expected list annotations."""
    matches: list[ListMatch] = []
    used_indices: set[int] = set()

    for exp in expected:
        exp_page = exp.get("page")
        match = ListMatch(
            expected_page=exp_page,
            expected_type=exp.get("type", "ordered"),
        )

        best_idx = -1
        for i, pl in enumerate(parsed):
            if i in used_indices:
                continue
            if exp_page is not None and pl.page is not None:
                if pl.page == exp_page:
                    best_idx = i
                    break
            elif pl.type == exp.get("type"):
                best_idx = i
                break

        if best_idx < 0:
            # Fallback: first unused list
            for i, pl in enumerate(parsed):
                if i not in used_indices:
                    best_idx = i
                    break

        if best_idx >= 0:
            used_indices.add(best_idx)
            pl = parsed[best_idx]
            match.matched = True
            match.type_correct = pl.type == exp.get("type", "ordered")

            exp_items = exp.get("approx_items", 0)
            if exp_items > 0:
                match.item_count_ok = abs(pl.items - exp_items) <= max(1, exp_items * 0.3)
            else:
                match.item_count_ok = True

            match.nesting_correct = pl.nested == exp.get("nested", False)

        matches.append(match)

    return matches


def compare_figures(
    parsed: list[Figure], expected: list[dict],
) -> list[FigureMatch]:
    """Match parsed figures against expected figure annotations."""
    matches: list[FigureMatch] = []
    used_indices: set[int] = set()

    for exp in expected:
        exp_page = exp.get("page")
        match = FigureMatch(expected_page=exp_page)

        best_idx = -1
        for i, pf in enumerate(parsed):
            if i in used_indices:
                continue
            if exp_page is not None and pf.page is not None:
                if pf.page == exp_page:
                    best_idx = i
                    break
            elif best_idx < 0:
                best_idx = i

        if best_idx >= 0:
            used_indices.add(best_idx)
            pf = parsed[best_idx]
            match.matched = True

            if exp.get("has_caption", False):
                match.caption_found = pf.has_caption
                caption_text = exp.get("caption_contains", "")
                if caption_text and pf.caption:
                    match.caption_correct = (
                        normalize_text(caption_text)
                        in normalize_text(pf.caption)
                    )
                elif not caption_text:
                    match.caption_correct = True
            else:
                match.caption_found = True
                match.caption_correct = True

        matches.append(match)

    return matches


# ---------------------------------------------------------------------------
# Top-level comparison
# ---------------------------------------------------------------------------


def compare_document(
    document_name: str,
    parsed: ParsedDocument,
    annotation: dict,
) -> ComparisonResult:
    """Compare a parsed document against its annotation.

    Args:
        document_name: Identifier for this document.
        parsed: The normalized parsed output.
        annotation: The YAML annotation dict with expected structure.
    """
    # Compare headings
    expected_headings = [
        Heading(text=h["text"], level=h["level"], page=h.get("page"))
        for h in annotation.get("headings", [])
    ]
    heading_matches, extra_headings = compare_headings(
        parsed.headings, expected_headings
    )

    # Compare tables
    table_matches = compare_tables(
        parsed.tables, annotation.get("tables", [])
    )

    # Compare lists
    list_matches = compare_lists(
        parsed.lists, annotation.get("lists", [])
    )

    # Compare figures
    figure_matches = compare_figures(
        parsed.figures, annotation.get("figures", [])
    )

    return ComparisonResult(
        document_name=document_name,
        heading_matches=heading_matches,
        table_matches=table_matches,
        list_matches=list_matches,
        figure_matches=figure_matches,
        extra_headings=extra_headings,
    )
