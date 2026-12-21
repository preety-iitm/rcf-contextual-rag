"""Pydantic v2 schemas for parsed scientific PDF documents and ingestion manifests.

Scientific Integrity Principles:
- Unavailable string metadata fields use ``NOT_REPORTED`` ("Not Reported") rather
  than guessed or fabricated values.
- Exact verbatim text, Markdown tables, units, symbols, and footnotes are preserved
  without normalization or inference so downstream modules retain full provenance.
- Every block, table, and figure retains ``paper_id``, ``page_number``,
  ``reading_order``, ``section_path``, and optional bounding-box coordinates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NOT_REPORTED: str = "Not Reported"

ParserBackend = Literal["docling", "pymupdf_fallback"]
BlockType = Literal[
    "heading",
    "paragraph",
    "list_item",
    "equation",
    "footnote",
    "caption",
    "reference",
    "page_header",
    "page_footer",
    "other",
]
CoordOrigin = Literal["TOPLEFT", "BOTTOMLEFT"]


class _StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class BoundingBox(_StrictBase):
    """Axis-aligned bounding box anchored to a 1-based PDF page."""

    x0: float
    y0: float
    x1: float
    y1: float
    page_number: int = Field(ge=1)
    coord_origin: CoordOrigin = "TOPLEFT"


class PaperMetadata(_StrictBase):
    """Bibliographic and file-level metadata extracted for a scientific paper."""

    paper_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    file_sha256: str = Field(min_length=64, max_length=64)
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)

    title: str = Field(default=NOT_REPORTED)
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = Field(default=None, ge=1900, le=2100)
    doi: str = Field(default=NOT_REPORTED)
    journal: str = Field(default=NOT_REPORTED)
    keywords: list[str] = Field(default_factory=list)

    pdf_producer: str = Field(default=NOT_REPORTED)
    pdf_creator: str = Field(default=NOT_REPORTED)

    # Audit map: field_name -> extraction source ("pdf_info", "xmp", "first_page_regex", "not_found")
    metadata_source: dict[str, str] = Field(default_factory=dict)


class TextBlock(_StrictBase):
    """A single verbatim text element positioned in multi-column reading order."""

    element_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    block_type: BlockType
    reading_order: int = Field(ge=0)
    page_number: int = Field(ge=1)
    section_path: list[str] = Field(default_factory=list)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    text: str
    bbox: BoundingBox | None = None
    source_backend: ParserBackend


class ExtractedTable(_StrictBase):
    """A verbatim extracted scientific table with caption, footnotes, and raw grid."""

    table_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    label: str = Field(default=NOT_REPORTED)
    caption: str = Field(default=NOT_REPORTED)
    footnotes: list[str] = Field(default_factory=list)
    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)

    markdown: str
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    num_rows: int = Field(default=0, ge=0, description="Number of data rows in ``rows``.")
    num_cols: int = Field(
        default=0,
        ge=0,
        description="Maximum column count across ``headers`` and ``rows``.",
    )
    bbox: BoundingBox | None = None
    source_backend: ParserBackend

    @model_validator(mode="after")
    def _sync_dimensions(self) -> "ExtractedTable":
        self.num_rows = len(self.rows)
        row_widths = [len(r) for r in self.rows]
        if self.headers:
            row_widths.append(len(self.headers))
        self.num_cols = max(row_widths) if row_widths else 0
        return self


class ExtractedFigure(_StrictBase):
    """Figure/scheme reference and caption preserving page and reading-order provenance."""

    figure_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    label: str = Field(default=NOT_REPORTED)
    caption: str = Field(default=NOT_REPORTED)
    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)
    bbox: BoundingBox | None = None
    source_backend: ParserBackend


class ParseQualityMetrics(_StrictBase):
    """Diagnostic indicators to audit ingestion fidelity before chunking or extraction."""

    total_text_chars: int = Field(ge=0)
    total_blocks: int = Field(ge=0)
    total_tables: int = Field(ge=0)
    total_figures: int = Field(ge=0)
    total_headings: int = Field(ge=0)
    tables_with_captions: int = Field(ge=0)
    tables_with_footnotes: int = Field(ge=0)
    figures_with_captions: int = Field(ge=0)
    pages_without_text: list[int] = Field(default_factory=list)
    likely_scanned_pdf: bool = False
    has_doi: bool = False
    has_year: bool = False
    parse_duration_seconds: float = Field(ge=0.0)


class ParsedDocument(_StrictBase):
    """Canonical Module 1 output persisted as ``<paper_id>.json``."""

    schema_version: str = "1.0.0"
    ingested_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    parser_backend: ParserBackend
    parser_versions: dict[str, str] = Field(default_factory=dict)
    fallback_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)

    metadata: PaperMetadata
    full_markdown: str = ""
    blocks: list[TextBlock] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    figures: list[ExtractedFigure] = Field(default_factory=list)
    page_texts: dict[int, str] = Field(default_factory=dict)
    quality: ParseQualityMetrics


class IngestionFileResult(_StrictBase):
    """Per-file outcome entry recorded in ``ingestion_manifest.json``."""

    source_filename: str
    paper_id: str | None = None
    status: Literal["succeeded", "skipped_cached", "failed"]
    parser_backend: ParserBackend | None = None
    used_fallback: bool = False
    output_json: str | None = None
    output_markdown: str | None = None
    doi: str = NOT_REPORTED
    publication_year: int | None = None
    page_count: int = 0
    num_blocks: int = 0
    num_tables: int = 0
    num_figures: int = 0
    likely_scanned_pdf: bool = False
    duration_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class IngestionRunSummary(_StrictBase):
    """Summary manifest for a batch or single-paper ingestion run."""

    started_at_utc: datetime
    finished_at_utc: datetime
    input_path: str
    output_dir: str
    requested_backend: Literal["auto", "docling", "pymupdf"]
    total_pdfs_found: int = Field(ge=0)
    processed_count: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    skipped_cached: int = Field(ge=0)
    used_fallback: int = Field(ge=0)
    failed: int = Field(ge=0)
    results: list[IngestionFileResult] = Field(default_factory=list)
