"""Parser adapter interface.

Implement an adapter to bridge your actual PDF parser's output
into the normalized ParsedDocument schema used by the evaluator.

To add your parser:
1. Create a new file (e.g. adapters/docling_adapter.py)
2. Implement a function matching the ParserAdapter protocol
3. Register it in ADAPTERS below
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .schema import (
    Figure,
    Heading,
    ListBlock,
    ParsedDocument,
    Table,
    TableCell,
)


class ParserAdapter(Protocol):
    """Protocol for parser adapters.

    A parser adapter takes a PDF path and returns a ParsedDocument.
    Implement this to plug in your actual parser (Docling, LlamaParse, etc).
    """

    def __call__(self, pdf_path: Path) -> ParsedDocument: ...


# ---------------------------------------------------------------------------
# Built-in adapter: load from a pre-computed JSON IR dump
# ---------------------------------------------------------------------------


def from_json_dump(pdf_path: Path) -> ParsedDocument:
    """Load a ParsedDocument from a JSON file alongside the PDF.

    Expects a .json file next to the PDF with the same stem, e.g.:
        corpus/doc001.pdf  ->  corpus/doc001.json

    JSON format:
    {
        "headings": [{"text": "...", "level": 1, "page": 1}],
        "tables": [{"page": 2, "rows": 5, "cols": 3, "has_header": true,
                     "cells": [{"row": 0, "col": 0, "text": "..."}]}],
        "lists": [{"type": "ordered", "items": 5, "page": 3, "nested": false}],
        "figures": [{"page": 4, "has_caption": true, "caption": "..."}]
    }
    """
    json_path = pdf_path.with_suffix(".json")
    if not json_path.exists():
        raise FileNotFoundError(
            f"No JSON IR dump found for {pdf_path.name}. "
            f"Expected: {json_path}\n"
            f"Run your parser on this PDF first and save the output as JSON, "
            f"or implement a live adapter."
        )

    data = json.loads(json_path.read_text())

    headings = [
        Heading(
            text=h["text"],
            level=h["level"],
            page=h.get("page"),
            confidence=h.get("confidence"),
        )
        for h in data.get("headings", [])
    ]

    tables = []
    for t in data.get("tables", []):
        cells = [
            TableCell(row=c["row"], col=c["col"], text=c["text"])
            for c in t.get("cells", [])
        ]
        tables.append(
            Table(
                page=t.get("page"),
                rows=t.get("rows", 0),
                cols=t.get("cols", 0),
                has_header=t.get("has_header", False),
                cells=cells,
            )
        )

    lists = [
        ListBlock(
            type=l["type"],
            items=l.get("items", 0),
            page=l.get("page"),
            nested=l.get("nested", False),
        )
        for l in data.get("lists", [])
    ]

    figures = [
        Figure(
            page=f.get("page"),
            has_caption=f.get("has_caption", False),
            caption=f.get("caption"),
        )
        for f in data.get("figures", [])
    ]

    return ParsedDocument(
        headings=headings, tables=tables, lists=lists, figures=figures
    )


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------

ADAPTERS: dict[str, ParserAdapter] = {
    "json": from_json_dump,
    # Add your own adapters here, e.g.:
    # "docling": docling_adapter.parse,
    # "llamaparse": llamaparse_adapter.parse,
}


def get_adapter(name: str) -> ParserAdapter:
    if name not in ADAPTERS:
        available = ", ".join(ADAPTERS.keys())
        raise ValueError(
            f"Unknown adapter '{name}'. Available: {available}"
        )
    return ADAPTERS[name]
