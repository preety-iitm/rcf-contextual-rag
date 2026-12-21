"""Pydantic v2 schemas for Module 2 preprocessing, section classification,
table/figure/caption/footnote linking, and provenance-tracked chunking.

Scientific Integrity Principles:
- Cleaned chunk ``text`` is stored alongside unmodified ``verbatim_text`` so
  citations can always be audited back to raw parsed PDF output.
- Large tables split strictly on data-row boundaries (never mid-row) and repeat
  caption, column headers, and footnotes in every ``table_row_group`` chunk.
- Separate experimental runs and section boundaries are never merged.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.document import NOT_REPORTED, BlockType, ParserBackend

CanonicalSection = Literal[
    "Front Matter",
    "Abstract",
    "Introduction",
    "Experimental Methods",
    "Results & Discussion",
    "Conclusions",
    "Acknowledgements",
    "Supporting Information",
    "References",
    "Other",
]

EnrichmentMode = Literal[
    "deterministic",
    "llm_plus_deterministic",
    "deterministic_fallback",
]

ChunkType = Literal[
    "prose",
    "table",
    "table_row_group",
    "figure_caption",
    "equation",
]


class _StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class PreprocessedBlock(_StrictBase):
    """A parsed text block enriched with cleaned text, hierarchy, section, and refs."""

    element_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    block_type: BlockType
    reading_order: int = Field(ge=0)
    page_number: int = Field(ge=1)

    raw_section_path: list[str] = Field(default_factory=list)
    section_path: list[str] = Field(default_factory=list)
    canonical_section: CanonicalSection

    text: str
    verbatim_text: str
    cleaned_transformations: list[str] = Field(default_factory=list)

    table_refs: list[str] = Field(default_factory=list)
    figure_refs: list[str] = Field(default_factory=list)
    source_backend: ParserBackend


class LinkedTable(_StrictBase):
    """A scientific table enriched with recovered caption, footnotes, and prose refs."""

    table_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    label: str = Field(default=NOT_REPORTED)
    caption: str = Field(default=NOT_REPORTED)
    footnotes: list[str] = Field(default_factory=list)

    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)
    canonical_section: CanonicalSection

    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    num_rows: int = Field(default=0, ge=0)
    num_cols: int = Field(default=0, ge=0)
    markdown: str = ""
    raw_markdown: str = ""

    referencing_element_ids: list[str] = Field(default_factory=list)
    referencing_snippets: list[str] = Field(default_factory=list)

    caption_recovered_from_block_id: str | None = None
    footnote_recovered_from_block_ids: list[str] = Field(default_factory=list)
    has_yield_basis_cue: bool = False
    source_backend: ParserBackend

    @model_validator(mode="after")
    def _sync_dimensions(self) -> "LinkedTable":
        self.num_rows = len(self.rows)
        widths = [len(r) for r in self.rows]
        if self.headers:
            widths.append(len(self.headers))
        self.num_cols = max(widths) if widths else 0
        return self


class LinkedFigure(_StrictBase):
    """A figure/scheme caption (native or paragraph-recovered) linked to prose mentions."""

    figure_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    label: str = Field(default=NOT_REPORTED)
    caption: str = Field(default=NOT_REPORTED)

    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)
    canonical_section: CanonicalSection

    recovered_from_block_id: str | None = None
    referencing_element_ids: list[str] = Field(default_factory=list)
    referencing_snippets: list[str] = Field(default_factory=list)
    source_backend: ParserBackend


class TrackedChunk(_StrictBase):
    """A single provenance-tracked chunk ready for Conventional or Contextual RAG."""

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    chunk_type: ChunkType

    paper_id: str = Field(min_length=1)
    doi: str = Field(default=NOT_REPORTED)
    title: str = Field(default=NOT_REPORTED)
    publication_year: int | None = Field(default=None, ge=1900, le=2100)

    canonical_section: CanonicalSection
    section_path: list[str] = Field(default_factory=list)

    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    page_numbers: list[int] = Field(default_factory=list)

    element_ids: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    figure_labels: list[str] = Field(default_factory=list)
    row_indices: list[int] = Field(
        default_factory=list,
        description="0-based data row indices included in table / table_row_group chunks.",
    )

    text: str
    verbatim_text: str
    token_estimate: int = Field(ge=0)
    char_count: int = Field(ge=0)

    overlap_prev_chunk_id: str | None = None
    overlap_char_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_pages(self) -> "TrackedChunk":
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        self.char_count = len(self.text)
        return self


class ChunkingStats(_StrictBase):
    """Diagnostic metrics for one preprocessed and chunked scientific paper."""

    total_blocks_in: int = Field(ge=0)
    blocks_dropped_boilerplate: int = Field(ge=0)
    blocks_dropped_references: int = Field(ge=0)
    blocks_consumed_into_tables_or_figures: int = Field(ge=0)

    total_chunks: int = Field(ge=0)
    prose_chunks: int = Field(ge=0)
    table_chunks: int = Field(ge=0)
    table_row_group_chunks: int = Field(ge=0)
    figure_caption_chunks: int = Field(ge=0)
    equation_chunks: int = Field(ge=0)

    methods_chunks: int = Field(ge=0)
    results_chunks: int = Field(ge=0)
    abstract_chunks: int = Field(ge=0)

    avg_chunk_tokens: float = Field(ge=0.0)
    max_chunk_tokens: int = Field(ge=0)

    total_tables: int = Field(ge=0)
    tables_with_captions: int = Field(ge=0)
    tables_with_footnotes: int = Field(ge=0)
    tables_with_prose_refs: int = Field(ge=0)
    table_captions_recovered: int = Field(ge=0)
    table_footnotes_recovered: int = Field(ge=0)

    total_figures: int = Field(ge=0)
    figures_recovered_from_paragraphs: int = Field(ge=0)
    figures_with_prose_refs: int = Field(ge=0)


class PreprocessedDocument(_StrictBase):
    """Canonical Module 2 output persisted as ``data/chunks/<paper_id>_preprocessed.json``."""

    schema_version: str = "1.0.0"
    processed_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    paper_id: str = Field(min_length=1)
    doi: str = Field(default=NOT_REPORTED)
    title: str = Field(default=NOT_REPORTED)
    publication_year: int | None = None
    source_parser_backend: ParserBackend

    section_counts: dict[str, int] = Field(default_factory=dict)
    linked_tables: list[LinkedTable] = Field(default_factory=list)
    linked_figures: list[LinkedFigure] = Field(default_factory=list)
    chunks: list[TrackedChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    stats: ChunkingStats


class ChunkingConfig(_StrictBase):
    """Tunable parameters for deterministic scientific preprocessing & chunking."""

    target_tokens: int = Field(default=380, ge=60, le=2000)
    max_tokens: int = Field(default=520, ge=80, le=3000)
    overlap_sentences: int = Field(default=1, ge=0, le=5)
    table_max_tokens: int = Field(default=750, ge=150, le=4000)
    include_references: bool = False
    include_figure_captions: bool = True
    include_equations: bool = True
    include_heading_in_chunk_text: bool = True

    @model_validator(mode="after")
    def _validate_budgets(self) -> "ChunkingConfig":
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be >= target_tokens")
        return self


class ChunkingRunFileResult(_StrictBase):
    """Per-paper entry recorded in ``chunking_manifest.json``."""

    source_json: str
    paper_id: str | None = None
    status: Literal["succeeded", "failed"]
    output_json: str | None = None
    num_chunks: int = 0
    num_tables: int = 0
    num_figures: int = 0
    methods_chunks: int = 0
    results_chunks: int = 0
    error: str | None = None


class ExperimentalTagMetadata(_StrictBase):
    """Rule-extracted, strictly grounded experimental metadata for hybrid filtering.

    Every list holds only explicitly observed values (never invented or imputed).
    Values preserve original units where applicable (e.g., ``"4.0 MPa H2"``, ``"3 h"``).
    """

    feedstocks: list[str] = Field(default_factory=list)
    catalysts: list[str] = Field(default_factory=list)
    solvents: list[str] = Field(default_factory=list)
    reactor_types: list[str] = Field(default_factory=list)
    temperatures: list[str] = Field(default_factory=list)
    pressures: list[str] = Field(default_factory=list)
    durations: list[str] = Field(default_factory=list)
    yield_bases: list[str] = Field(default_factory=list)
    has_experimental_table: bool = False


class ContextualChunk(_StrictBase):
    """A provenance-tracked chunk enriched with a non-destructive context header.

    ``contextualized_text`` prepends ``context_header`` for dense/BM25 retrieval,
    while ``raw_chunk_text`` and ``verbatim_text`` remain unmodified for strict
    citation auditing and experiment-boundary preservation.
    """

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    chunk_type: ChunkType

    paper_id: str = Field(min_length=1)
    doi: str = Field(default=NOT_REPORTED)
    title: str = Field(default=NOT_REPORTED)
    publication_year: int | None = Field(default=None, ge=1900, le=2100)

    canonical_section: CanonicalSection
    section_path: list[str] = Field(default_factory=list)

    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    page_numbers: list[int] = Field(default_factory=list)

    element_ids: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    figure_labels: list[str] = Field(default_factory=list)
    row_indices: list[int] = Field(default_factory=list)

    enrichment_mode: EnrichmentMode = "deterministic"
    llm_enrichment_note: str | None = None
    context_header: str
    contextualized_text: str
    raw_chunk_text: str
    verbatim_text: str

    chunk_metadata: ExperimentalTagMetadata = Field(default_factory=ExperimentalTagMetadata)
    paper_methods_metadata: ExperimentalTagMetadata = Field(
        default_factory=ExperimentalTagMetadata
    )
    # Combined deduplicated tags indexed into Qdrant payload for metadata filtering
    filter_metadata: ExperimentalTagMetadata = Field(default_factory=ExperimentalTagMetadata)

    token_estimate: int = Field(ge=0)
    char_count: int = Field(ge=0)
    overlap_prev_chunk_id: str | None = None
    overlap_char_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_contextual(self) -> "ContextualChunk":
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        self.char_count = len(self.contextualized_text)
        return self


class ChunkingRunSummary(_StrictBase):
    """Summary manifest saved as ``data/chunks/chunking_manifest.json``."""

    started_at_utc: datetime
    finished_at_utc: datetime
    input_path: str
    output_dir: str
    output_jsonl: str
    config: ChunkingConfig
    total_papers: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    results: list[ChunkingRunFileResult] = Field(default_factory=list)
