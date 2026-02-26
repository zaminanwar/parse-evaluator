"""Normalized IR schema for evaluation.

The parser adapter converts your actual IR into these dataclasses.
The comparison engine works on these normalized representations.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Heading:
    text: str
    level: int
    page: int | None = None
    confidence: float | None = None


@dataclass
class TableCell:
    row: int
    col: int
    text: str


@dataclass
class Table:
    page: int | None = None
    rows: int = 0
    cols: int = 0
    has_header: bool = False
    cells: list[TableCell] = field(default_factory=list)


@dataclass
class ListBlock:
    """A detected list (ordered or unordered)."""

    type: str  # "ordered" or "unordered"
    items: int = 0
    page: int | None = None
    nested: bool = False


@dataclass
class Figure:
    page: int | None = None
    has_caption: bool = False
    caption: str | None = None


@dataclass
class ParsedDocument:
    """Normalized representation of a parsed PDF.

    This is what your adapter should produce from the actual parser IR,
    and what annotations describe as the expected output.
    """

    headings: list[Heading] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    lists: list[ListBlock] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
