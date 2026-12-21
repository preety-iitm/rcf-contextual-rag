"""CLI entry point for Module 1: Scientific PDF Ingestion (Docling + PyMuPDF).

Examples:
    # 1-paper sanity check (strict Docling or automatic fallback)
    python scripts/run_ingestion.py --input path/to/paper.pdf --max-papers 1

    # Batch ingestion from data/raw_papers/ (scales from 1 -> 10 -> 20 PDFs)
    python scripts/run_ingestion.py --max-papers 10
    python scripts/run_ingestion.py --max-papers 20

    # Fast PyMuPDF-only metadata/fallback verification
    python scripts/run_ingestion.py --input tests/fixtures/synthetic_rcf_paper.pdf --backend pymupdf
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

# Allow direct execution via `python scripts/run_ingestion.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.ingestion.pdf_parser import (
    ScientificPDFParser,
    compute_file_sha256,
    generate_paper_id,
    render_document_markdown,
)
from src.schemas.document import (
    NOT_REPORTED,
    IngestionFileResult,
    IngestionRunSummary,
    ParsedDocument,
)

logger = logging.getLogger("run_ingestion")


def discover_pdfs(input_path: Path, max_papers: int) -> list[Path]:
    """Return sorted PDF files from a single file path or directory."""
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Input file is not a PDF: {input_path}")
        return [input_path.resolve()]
    if input_path.is_dir():
        pdfs = sorted(
            p.resolve() for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
        )
        return pdfs[:max_papers]
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _try_load_cached_result(
    pdf_path: Path,
    output_dir: Path,
) -> IngestionFileResult | None:
    sha256 = compute_file_sha256(pdf_path)
    paper_id = generate_paper_id(pdf_path, sha256)
    json_path = output_dir / f"{paper_id}.json"
    md_path = output_dir / f"{paper_id}.md"
    if not json_path.exists():
        return None
    try:
        doc = ParsedDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
        if doc.metadata.file_sha256 != sha256:
            return None
        return IngestionFileResult(
            source_filename=pdf_path.name,
            paper_id=doc.metadata.paper_id,
            status="skipped_cached",
            parser_backend=doc.parser_backend,
            used_fallback=doc.fallback_reason is not None,
            output_json=str(json_path),
            output_markdown=str(md_path) if md_path.exists() else None,
            doi=doc.metadata.doi,
            publication_year=doc.metadata.publication_year,
            page_count=doc.metadata.page_count,
            num_blocks=doc.quality.total_blocks,
            num_tables=doc.quality.total_tables,
            num_figures=doc.quality.total_figures,
            likely_scanned_pdf=doc.quality.likely_scanned_pdf,
            duration_seconds=0.0,
            warnings=doc.warnings,
        )
    except Exception:
        return None


def _print_summary(summary: IngestionRunSummary) -> None:
    print("\n=== Module 1 PDF Ingestion Summary ===")
    print(f"Input:            {summary.input_path}")
    print(f"Output directory: {summary.output_dir}")
    print(f"Backend mode:     {summary.requested_backend}")
    print(
        f"PDFs found: {summary.total_pdfs_found} | "
        f"Succeeded: {summary.succeeded} | "
        f"Cached: {summary.skipped_cached} | "
        f"Fallback: {summary.used_fallback} | "
        f"Failed: {summary.failed}"
    )
    print("-" * 100)
    print(
        f"{'Paper ID':<34} {'Status':<15} {'Backend':<17} "
        f"{'Pg':>3} {'Blk':>4} {'Tbl':>3} {'Fig':>3} {'Year':>5} {'Time(s)':>7}"
    )
    print("-" * 100)
    for res in summary.results:
        pid = (res.paper_id or res.source_filename)[:33]
        year_str = str(res.publication_year) if res.publication_year is not None else "N/R"
        backend_str = res.parser_backend or "-"
        print(
            f"{pid:<34} {res.status:<15} {backend_str:<17} "
            f"{res.page_count:>3} {res.num_blocks:>4} {res.num_tables:>3} "
            f"{res.num_figures:>3} {year_str:>5} {res.duration_seconds:>7.2f}"
        )
        if res.doi != NOT_REPORTED:
            print(f"   DOI: {res.doi}")
        for warn in res.warnings:
            print(f"   [WARN] {warn}")
        if res.error:
            print(f"   [ERROR] {res.error}")
    print("-" * 100)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Ingest scientific PDFs with IBM Docling (primary) and PyMuPDF (metadata + fallback)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.resolved_raw_papers_dir,
        help="Single PDF path or directory containing PDFs (default: data/raw_papers).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.resolved_parsed_docs_dir,
        help="Output directory for parsed JSON, Markdown, and manifest (default: data/parsed).",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=settings.corpus_max_papers,
        help="Maximum number of PDFs to process from a directory (default: 20).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "docling", "pymupdf"),
        default="auto",
        help="auto=Docling with PyMuPDF fallback, docling=strict Docling, pymupdf=PyMuPDF only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-parse PDFs even if a matching SHA-256 cached JSON output exists.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    settings = get_settings()
    settings.ensure_directories()

    input_path = args.input if args.input.is_absolute() else args.input.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_backend: Literal["auto", "docling", "pymupdf"] = args.backend

    started_at = datetime.now(timezone.utc)
    pdf_files = discover_pdfs(input_path, args.max_papers)
    if not pdf_files:
        logger.warning(
            "No PDF files found at %s. Place 1-20 PDFs in data/raw_papers/ or pass --input <file.pdf>.",
            input_path,
        )
        return 0

    parser = ScientificPDFParser(settings=settings)
    results: list[IngestionFileResult] = []
    succeeded = 0
    skipped_cached = 0
    used_fallback = 0
    failed = 0

    for idx, pdf_path in enumerate(pdf_files, start=1):
        logger.info("[%d/%d] Processing %s", idx, len(pdf_files), pdf_path.name)
        if not args.overwrite:
            cached = _try_load_cached_result(pdf_path, output_dir)
            if cached is not None:
                logger.info("Skipping %s (matching SHA-256 cache found).", pdf_path.name)
                results.append(cached)
                skipped_cached += 1
                if cached.used_fallback:
                    used_fallback += 1
                continue

        try:
            doc = parser.parse(pdf_path=pdf_path, backend=requested_backend)
            json_path = output_dir / f"{doc.metadata.paper_id}.json"
            md_path = output_dir / f"{doc.metadata.paper_id}.md"

            json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
            md_path.write_text(render_document_markdown(doc), encoding="utf-8")

            is_fallback = doc.fallback_reason is not None
            if is_fallback:
                used_fallback += 1
            succeeded += 1
            results.append(
                IngestionFileResult(
                    source_filename=pdf_path.name,
                    paper_id=doc.metadata.paper_id,
                    status="succeeded",
                    parser_backend=doc.parser_backend,
                    used_fallback=is_fallback,
                    output_json=str(json_path),
                    output_markdown=str(md_path),
                    doi=doc.metadata.doi,
                    publication_year=doc.metadata.publication_year,
                    page_count=doc.metadata.page_count,
                    num_blocks=doc.quality.total_blocks,
                    num_tables=doc.quality.total_tables,
                    num_figures=doc.quality.total_figures,
                    likely_scanned_pdf=doc.quality.likely_scanned_pdf,
                    duration_seconds=doc.quality.parse_duration_seconds,
                    warnings=doc.warnings,
                )
            )
        except Exception as exc:
            logger.exception("Failed to ingest %s", pdf_path.name)
            failed += 1
            results.append(
                IngestionFileResult(
                    source_filename=pdf_path.name,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    finished_at = datetime.now(timezone.utc)
    summary = IngestionRunSummary(
        started_at_utc=started_at,
        finished_at_utc=finished_at,
        input_path=str(input_path),
        output_dir=str(output_dir),
        requested_backend=requested_backend,
        total_pdfs_found=len(pdf_files),
        processed_count=len(results),
        succeeded=succeeded,
        skipped_cached=skipped_cached,
        used_fallback=used_fallback,
        failed=failed,
        results=results,
    )

    manifest_path = output_dir / "ingestion_manifest.json"
    manifest_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    _print_summary(summary)
    print(f"Manifest saved to: {manifest_path}\n")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
