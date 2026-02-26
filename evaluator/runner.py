"""Evaluation runner.

Orchestrates: load annotations -> parse PDFs -> compare -> score -> report.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .adapter import get_adapter
from .compare import compare_document
from .metrics import CorpusScore, score_corpus
from .report import format_scorecard, save_scorecard
from .schema import ParsedDocument


def load_annotation(path: Path) -> dict:
    """Load a YAML annotation file."""
    with open(path) as f:
        return yaml.safe_load(f)


def find_corpus_pairs(
    corpus_dir: Path,
    annotations_dir: Path,
) -> list[tuple[Path, Path]]:
    """Find (pdf, annotation) pairs.

    Matches by stem: corpus/doc001.pdf <-> annotations/doc001.yaml
    """
    annotation_files = {
        p.stem: p
        for p in annotations_dir.glob("*.yaml")
        if not p.name.startswith("_")  # skip schema/template files
    }

    pairs: list[tuple[Path, Path]] = []
    for pdf in sorted(corpus_dir.glob("*.pdf")):
        if pdf.stem in annotation_files:
            pairs.append((pdf, annotation_files[pdf.stem]))
        else:
            print(f"  Warning: No annotation for {pdf.name}, skipping")

    # Also warn about annotations without PDFs
    pdf_stems = {p.stem for p in corpus_dir.glob("*.pdf")}
    for stem, ann_path in annotation_files.items():
        if stem not in pdf_stems:
            print(f"  Warning: Annotation {ann_path.name} has no matching PDF")

    return pairs


def run_evaluation(
    corpus_dir: Path,
    annotations_dir: Path,
    adapter_name: str = "json",
    output_dir: Path | None = None,
) -> CorpusScore:
    """Run a full evaluation across the corpus.

    Args:
        corpus_dir: Directory containing PDF files.
        annotations_dir: Directory containing YAML annotation files.
        adapter_name: Which parser adapter to use.
        output_dir: Where to save results. Defaults to ./results/.

    Returns:
        CorpusScore with full evaluation results.
    """
    if output_dir is None:
        output_dir = Path("results")

    adapter = get_adapter(adapter_name)

    # Find matching pairs
    pairs = find_corpus_pairs(corpus_dir, annotations_dir)
    if not pairs:
        print("No corpus pairs found. Make sure PDF and annotation stems match.")
        return CorpusScore(overall=0.0)

    print(f"Found {len(pairs)} document(s) to evaluate.\n")

    # Parse and compare each document
    results = []
    frequency_weights: dict[str, float] = {}

    for pdf_path, ann_path in pairs:
        doc_name = pdf_path.stem
        print(f"  Evaluating: {doc_name}...")

        annotation = load_annotation(ann_path)

        # Track frequency weight from annotation
        freq = annotation.get("frequency", "medium")
        freq_map = {"high": 3.0, "medium": 2.0, "low": 1.0}
        frequency_weights[doc_name] = freq_map.get(freq, 2.0)

        # Parse the PDF
        try:
            parsed: ParsedDocument = adapter(pdf_path)
        except Exception as e:
            print(f"    ERROR parsing {doc_name}: {e}")
            # Create empty parsed doc so it shows as 0% in the report
            parsed = ParsedDocument()

        # Compare against annotation
        result = compare_document(doc_name, parsed, annotation)
        results.append(result)

    # Score the corpus
    print()
    corpus_score = score_corpus(results, frequency_weights)

    # Print and save
    scorecard = format_scorecard(corpus_score)
    print(scorecard)

    text_path, json_path = save_scorecard(corpus_score, output_dir)
    print(f"Results saved to:")
    print(f"  Text: {text_path}")
    print(f"  JSON: {json_path}")

    return corpus_score
