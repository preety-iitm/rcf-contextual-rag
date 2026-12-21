"""Module 4: Contextual RAG chunk enrichment (preserving experiment boundaries)
and hybrid Qdrant indexing (dense ``BAAI/bge-m3`` + chemistry-aware BM25 sparse
+ experimental metadata payloads).

Key Scientific Guarantees:
- 1-to-1 correspondence with Module 2 ``TrackedChunk`` IDs — never merges
  separate experiments or table runs.
- Non-destructive enrichment: ``context_header`` is prepended only in
  ``contextualized_text``; ``raw_chunk_text`` and ``verbatim_text`` stay untouched.
- Strictly grounded tags: only explicitly reported values are extracted;
  shared Methods context is explicitly flagged as paper-level so it cannot
  silently override a run-specific table entry.
- Optional free-tier LLM situating context (``use_llm=True``) caches in SQLite
  and degrades cleanly to deterministic scientific context when API keys are absent.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.llm.client import (
    AllProvidersFailedError,
    FreeTierLLMClient,
    NoConfiguredProviderError,
)
from src.preprocessing.chunker import estimate_tokens
from src.retrieval.embeddings import (
    BM25SparseEncoder,
    BgeM3DenseEncoder,
    DenseEncoderProtocol,
)
from src.retrieval.vector_store import (
    LocalQdrantStore,
    RetrievedChunk,
    SearchFilter,
    chunk_to_payload,
)
from src.schemas.chunk import (
    ContextualChunk,
    EnrichmentMode,
    ExperimentalTagMetadata,
    LinkedTable,
    PreprocessedDocument,
    TrackedChunk,
)
from src.schemas.document import NOT_REPORTED

logger = logging.getLogger(__name__)

CONTEXTUAL_COLLECTION = "rcf_contextual"
DEFAULT_BM25_STATE_FILENAME = "bm25_contextual_state.json"
DEFAULT_CONTEXTUAL_JSONL_FILENAME = "contextual_chunks.jsonl"

# ---------------------------------------------------------------------------
# High-precision domain regex extractors (biomass / lignin / RCF)
# ---------------------------------------------------------------------------
_FEEDSTOCK_RE = re.compile(
    r"\b("
    r"(?:debarked\s+)?(?:birch|poplar|spruce|pine|beech|oak|eucalyptus|maple|willow|bamboo)\s+sawdust"
    r"|corn\s+stover|wheat\s+straw|rice\s+straw|sugarcane\s+bagasse|bagasse"
    r"|switchgrass|miscanthus|olive\s+pomace|almond\s+shell|walnut\s+shell"
    r"|kraft\s+lignin|organosolv\s+lignin|alkali\s+lignin|lignosulfonate"
    r"|birch|poplar|spruce|pine|beech|oak|eucalyptus|maple|willow|bamboo|softwood|hardwood"
    r")\b",
    re.IGNORECASE,
)

# Case-sensitive metal/support notation prevents false positives like "w/v" or "and/or".
_CATALYST_RE = re.compile(
    r"\b(?:"
    r"Raney\s+Ni"
    r"|(?:NiMo|CoMo|NiW|CoW)/(?:Al2O3|γ-Al2O3|SiO2|AC|C|TiO2)"
    r"|(?:Zn/Pd|Pd/Zn|Pt/Zn|Ru/Zn)/(?:C|AC|Al2O3|SiO2)"
    r"|(?:Ru|Pd|Pt|Ni|Rh|Cu|Fe|Co|Mo|W|Zn|Cr|Mn|Re|Ir|Au|Ag)"
    r"(?:[-/](?:Ru|Pd|Pt|Ni|Rh|Cu|Fe|Co|Mo|W|Zn|Cr|Mn|Re|Ir|Au|Ag))?"
    r"/(?:C|AC|Al2O3|γ-Al2O3|SiO2|TiO2|ZrO2|CeO2|MgO|CaO|ZSM-5|HZSM-5|SBA-15|HY|USY|H-beta|CNT|rGO)"
    r"|Mo2C|WC|CuOx"
    r")\b"
)

_SOLVENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("methanol/water", re.compile(r"\b(?:methanol|meoh)\s*/\s*(?:water|h2o)\b", re.IGNORECASE)),
    ("ethanol/water", re.compile(r"\b(?:ethanol|etoh)\s*/\s*(?:water|h2o)\b", re.IGNORECASE)),
    ("dioxane/water", re.compile(r"\b(?:1,4-)?dioxane\s*/\s*(?:water|h2o)\b", re.IGNORECASE)),
    ("methanol", re.compile(r"\b(?:methanol|meoh)\b", re.IGNORECASE)),
    ("ethanol", re.compile(r"\b(?:ethanol|etoh)\b", re.IGNORECASE)),
    ("isopropanol", re.compile(r"\b(?:isopropanol|2-propanol|ipa)\b", re.IGNORECASE)),
    ("n-butanol", re.compile(r"\b(?:n-butanol|1-butanol)\b", re.IGNORECASE)),
    ("1,4-dioxane", re.compile(r"\b1,4-dioxane\b", re.IGNORECASE)),
    ("THF", re.compile(r"\b(?:tetrahydrofuran|thf)\b", re.IGNORECASE)),
    ("GVL", re.compile(r"\b(?:gamma-valerolactone|γ-valerolactone|gvl)\b", re.IGNORECASE)),
    ("ethylene glycol", re.compile(r"\bethylene\s+glycol\b", re.IGNORECASE)),
    ("glycerol", re.compile(r"\bglycerol\b", re.IGNORECASE)),
    ("acetic acid", re.compile(r"\bacetic\s+acid\b", re.IGNORECASE)),
    ("formic acid", re.compile(r"\bformic\s+acid\b", re.IGNORECASE)),
    ("supercritical CO2", re.compile(r"\bsupercritical\s+co2\b", re.IGNORECASE)),
    ("water", re.compile(r"\bwater\b", re.IGNORECASE)),
)

_REACTOR_RE = re.compile(
    r"\b("
    r"Parr\s+batch\s+autoclave|batch\s+autoclave|semi-batch\s+reactor|"
    r"flow-through\s+reactor|fixed-bed\s+reactor|packed-bed\s+reactor|"
    r"continuous-flow\s+reactor|microreactor|tubular\s+reactor|"
    r"stirred-tank\s+reactor|batch\s+reactor|autoclave"
    r")\b",
    re.IGNORECASE,
)

_TEMPERATURE_RE = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*°\s*C\b")
_PRESSURE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(MPa|bar|psi|atm)(?:\s+(H2|N2|Ar|air|CO2|He))?\b"
)
_DURATION_RE = re.compile(
    r"(?:for|held\s+for|duration|time|reaction\s+time|,|\()\s*"
    r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|mins|minutes?)\b",
    re.IGNORECASE,
)
_YIELD_BASIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "wt% on Klason lignin",
        re.compile(
            r"\bwt\s*%\s*(?:on|based\s+on)\s+(?:a\s+)?(?:klason\s+lignin|kl\b)"
            r"|\bwt\s*%\s*kl\b",
            re.IGNORECASE,
        ),
    ),
    (
        "wt% on original lignin",
        re.compile(r"\bwt\s*%\s*(?:on|based\s+on)\s+(?:original|initial|native)\s+lignin\b", re.IGNORECASE),
    ),
    (
        "wt% on dry biomass",
        re.compile(r"\bwt\s*%\s*(?:on|based\s+on)\s+(?:a\s+)?dry\s+(?:biomass|wood|feedstock)\b", re.IGNORECASE),
    ),
    (
        "dry biomass basis",
        re.compile(r"\bon\s+a\s+dry\s+biomass\s+basis\b", re.IGNORECASE),
    ),
    (
        "mol% on lignin",
        re.compile(r"\b(?:c-)?mol\s*%\s*(?:on|based\s+on)\s+(?:klason\s+)?lignin\b", re.IGNORECASE),
    ),
    (
        "carbon yield",
        re.compile(r"\bcarbon\s+yield\b", re.IGNORECASE),
    ),
)

_LLM_CONTEXT_SYSTEM_PROMPT = """You write concise situating context headers for scientific RAG retrieval over biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF) papers.

Rules:
1. Write 2-3 short, factual sentences situating the chunk within the paper, linking any shared Experimental Methods parameters ONLY when explicitly stated in the paper digest.
2. NEVER invent, estimate, or alter any numerical value, unit, or yield basis.
3. NEVER merge separate experimental runs or claim a single catalyst/condition applies to every row of a multi-run table.
4. Explicitly state if a referenced condition is "Not Reported" in the digest.
"""


class _LLMContextNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    situating_context: str = Field(min_length=10, max_length=700)
    experiment_boundary_note: str = Field(default="Preserve individual run entries separately.")


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen_lower: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = re.sub(r"\s+", " ", item).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            out.append(cleaned)
    return out


def extract_experimental_tags(
    text: str,
    *,
    has_experimental_table: bool = False,
) -> ExperimentalTagMetadata:
    """Extract strictly grounded experimental tags from scientific text preserving units."""
    if not text or not text.strip():
        return ExperimentalTagMetadata(has_experimental_table=has_experimental_table)

    # Feedstocks (keep most specific phrase like "birch sawdust" alongside deduplication)
    raw_feedstocks = _dedupe_preserve_order(m.group(1).lower() for m in _FEEDSTOCK_RE.finditer(text))
    # Prefer specific "birch sawdust" over bare "birch" if both appear
    feedstocks = [
        fs for fs in raw_feedstocks
        if not any(other != fs and fs in other for other in raw_feedstocks)
    ]

    catalysts = _dedupe_preserve_order(m.group(0) for m in _CATALYST_RE.finditer(text))

    solvents: list[str] = []
    for label, pat in _SOLVENT_PATTERNS:
        if pat.search(text):
            # Avoid adding bare "methanol" if only "methanol/water" matched
            if label in {"methanol", "ethanol", "water"} and any(
                label in existing for existing in solvents
            ):
                continue
            solvents.append(label)

    reactor_types = _dedupe_preserve_order(m.group(1).lower() for m in _REACTOR_RE.finditer(text))

    temps: list[str] = []
    for m in _TEMPERATURE_RE.finditer(text):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if 20.0 <= val <= 700.0:
            temps.append(f"{m.group(1)} °C")
    temperatures = _dedupe_preserve_order(temps)

    pressures = _dedupe_preserve_order(
        f"{m.group(1)} {m.group(2)}" + (f" {m.group(3)}" if m.group(3) else "")
        for m in _PRESSURE_RE.finditer(text)
    )
    durations = _dedupe_preserve_order(
        f"{m.group(1)} {m.group(2).lower()}"
        for m in _DURATION_RE.finditer(text)
    )
    yield_bases = [
        label for label, pat in _YIELD_BASIS_PATTERNS if pat.search(text)
    ]

    return ExperimentalTagMetadata(
        feedstocks=feedstocks,
        catalysts=catalysts,
        solvents=solvents,
        reactor_types=reactor_types,
        temperatures=temperatures,
        pressures=pressures,
        durations=durations,
        yield_bases=yield_bases,
        has_experimental_table=has_experimental_table,
    )


def _merge_tag_metadata(
    primary: ExperimentalTagMetadata,
    secondary: ExperimentalTagMetadata,
    *,
    has_experimental_table: bool,
) -> ExperimentalTagMetadata:
    def _merge_lists(a: list[str], b: list[str]) -> list[str]:
        return _dedupe_preserve_order([*a, *b])

    return ExperimentalTagMetadata(
        feedstocks=_merge_lists(primary.feedstocks, secondary.feedstocks),
        catalysts=_merge_lists(primary.catalysts, secondary.catalysts),
        solvents=_merge_lists(primary.solvents, secondary.solvents),
        reactor_types=_merge_lists(primary.reactor_types, secondary.reactor_types),
        temperatures=_merge_lists(primary.temperatures, secondary.temperatures),
        pressures=_merge_lists(primary.pressures, secondary.pressures),
        durations=_merge_lists(primary.durations, secondary.durations),
        yield_bases=_merge_lists(primary.yield_bases, secondary.yield_bases),
        has_experimental_table=has_experimental_table,
    )


def _format_tag_summary(meta: ExperimentalTagMetadata) -> str:
    parts: list[str] = []
    if meta.feedstocks:
        parts.append(f"Feedstock: {', '.join(meta.feedstocks)}")
    if meta.catalysts:
        parts.append(f"Catalyst(s): {', '.join(meta.catalysts)}")
    if meta.solvents:
        parts.append(f"Solvent: {', '.join(meta.solvents)}")
    if meta.reactor_types:
        parts.append(f"Reactor: {', '.join(meta.reactor_types)}")
    if meta.temperatures:
        parts.append(f"T: {', '.join(meta.temperatures)}")
    if meta.pressures:
        parts.append(f"P: {', '.join(meta.pressures)}")
    if meta.durations:
        parts.append(f"Duration: {', '.join(meta.durations)}")
    if meta.yield_bases:
        parts.append(f"Basis: {', '.join(meta.yield_bases)}")
    return " | ".join(parts)


def build_paper_methods_metadata(doc: PreprocessedDocument) -> tuple[ExperimentalTagMetadata, str]:
    """Extract paper-level Experimental Methods anchors and a compact digest text."""
    methods_texts = [
        c.raw_chunk_text if hasattr(c, "raw_chunk_text") else c.text
        for c in doc.chunks
        if c.canonical_section == "Experimental Methods"
    ]
    abstract_texts = [
        c.text for c in doc.chunks if c.canonical_section == "Abstract"
    ]
    methods_meta = extract_experimental_tags("\n\n".join(methods_texts))
    # Fill only missing high-level anchors (feedstock, solvent, reactor) from Abstract
    if abstract_texts:
        abs_meta = extract_experimental_tags("\n\n".join(abstract_texts))
        if not methods_meta.feedstocks:
            methods_meta.feedstocks = abs_meta.feedstocks
        if not methods_meta.solvents:
            methods_meta.solvents = abs_meta.solvents
        if not methods_meta.reactor_types:
            methods_meta.reactor_types = abs_meta.reactor_types

    digest_parts = [f"Title: {doc.title}"]
    if abstract_texts:
        digest_parts.append("Abstract: " + " ".join(abstract_texts)[:800])
    if methods_texts:
        digest_parts.append("Experimental Methods: " + "\n".join(methods_texts)[:1400])
    digest = "\n".join(digest_parts)
    return methods_meta, digest


def build_deterministic_context_header(
    chunk: TrackedChunk,
    doc: PreprocessedDocument,
    chunk_meta: ExperimentalTagMetadata,
    methods_meta: ExperimentalTagMetadata,
    linked_tables_by_id: dict[str, LinkedTable],
) -> str:
    """Build a non-destructive, strictly grounded scientific context header."""
    year_str = str(doc.publication_year) if doc.publication_year is not None else NOT_REPORTED
    pages_str = (
        f"p.{chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pp.{chunk.page_start}-{chunk.page_end}"
    )
    path_str = " > ".join(chunk.section_path) if chunk.section_path else chunk.canonical_section
    lines = [
        "[Context]",
        f"Paper: {doc.title} ({year_str} | DOI: {doc.doi} | ID: {doc.paper_id})",
        f"Location: {chunk.canonical_section} | {path_str} | {pages_str} | type={chunk.chunk_type}",
    ]

    if chunk.chunk_type in {"table", "table_row_group"} and chunk.table_ids:
        lt = linked_tables_by_id.get(chunk.table_ids[0])
        if lt is not None:
            row_note = ""
            if chunk.row_indices:
                row_note = (
                    f" (rows {chunk.row_indices[0] + 1}-{chunk.row_indices[-1] + 1}"
                    f" of {lt.num_rows}; keep each row as a distinct run)"
                )
            cap_short = lt.caption[:180] if lt.caption != NOT_REPORTED else NOT_REPORTED
            basis_flag = "explicit" if lt.has_yield_basis_cue else "Not Reported in header/caption/footnotes"
            lines.append(f"Table: {lt.label}{row_note} | Caption: {cap_short} | Basis cue: {basis_flag}")
    elif chunk.table_labels:
        lines.append(f"Referenced tables: {', '.join(chunk.table_labels)}")
    if chunk.figure_labels:
        lines.append(f"Referenced figures: {', '.join(chunk.figure_labels)}")

    chunk_summary = _format_tag_summary(chunk_meta)
    if chunk_summary:
        lines.append(f"Chunk-specific mentions: {chunk_summary}")

    methods_summary = _format_tag_summary(methods_meta)
    if methods_summary and chunk.canonical_section != "Experimental Methods":
        lines.append(
            f"Shared paper Methods context (check run-specific table values first): {methods_summary}"
        )
    elif not methods_summary and chunk.canonical_section in {"Results & Discussion", "Abstract"}:
        lines.append("Shared paper Methods context: Not Reported")

    return "\n".join(lines)


def _generate_llm_context_note(
    llm_client: FreeTierLLMClient,
    paper_digest: str,
    chunk: TrackedChunk,
    deterministic_header: str,
) -> tuple[str | None, EnrichmentMode]:
    prompt = (
        f"Paper Digest:\n{paper_digest}\n\n"
        f"Deterministic Context:\n{deterministic_header}\n\n"
        f"Target Chunk (chunk_id={chunk.chunk_id}):\n{chunk.text[:2200]}\n\n"
        "Return JSON with fields 'situating_context' (2-3 factual sentences situating "
        "this chunk and linking explicitly stated Methods parameters) and "
        "'experiment_boundary_note' (confirming whether multiple distinct runs appear)."
    )
    try:
        note, _ = llm_client.generate_structured(
            prompt=prompt,
            schema=_LLMContextNote,
            system_prompt=_LLM_CONTEXT_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
            prompt_version="contextual_rag_header_v1",
        )
        return note.situating_context.strip(), "llm_plus_deterministic"
    except (NoConfiguredProviderError, AllProvidersFailedError) as exc:
        logger.warning(
            "LLM context enrichment unavailable for %s (%s); using deterministic fallback.",
            chunk.chunk_id,
            exc,
        )
        return None, "deterministic_fallback"
    except Exception as exc:
        logger.warning(
            "LLM context enrichment parse/validation failed for %s (%s); using deterministic fallback.",
            chunk.chunk_id,
            exc,
        )
        return None, "deterministic_fallback"


def contextualize_document(
    doc: PreprocessedDocument,
    *,
    llm_client: FreeTierLLMClient | None = None,
    use_llm: bool = False,
) -> list[ContextualChunk]:
    """Produce non-destructively enriched ``ContextualChunk`` records for one paper."""
    methods_meta, paper_digest = build_paper_methods_metadata(doc)
    linked_tables_by_id = {lt.table_id: lt for lt in doc.linked_tables}
    contextual_chunks: list[ContextualChunk] = []

    for chunk in doc.chunks:
        is_table = chunk.chunk_type in {"table", "table_row_group"}
        chunk_meta = extract_experimental_tags(chunk.text, has_experimental_table=is_table)

        # Include table footnote/caption cues already linked on the LinkedTable if missing
        if is_table and chunk.table_ids:
            lt = linked_tables_by_id.get(chunk.table_ids[0])
            if lt is not None:
                extra_txt = " ".join([lt.caption, *lt.footnotes])
                extra_meta = extract_experimental_tags(extra_txt, has_experimental_table=True)
                chunk_meta = _merge_tag_metadata(
                    chunk_meta, extra_meta, has_experimental_table=True
                )

        header = build_deterministic_context_header(
            chunk=chunk,
            doc=doc,
            chunk_meta=chunk_meta,
            methods_meta=methods_meta,
            linked_tables_by_id=linked_tables_by_id,
        )

        enrichment_mode: EnrichmentMode = "deterministic"
        llm_note: str | None = None
        if use_llm and llm_client is not None:
            llm_note, enrichment_mode = _generate_llm_context_note(
                llm_client=llm_client,
                paper_digest=paper_digest,
                chunk=chunk,
                deterministic_header=header,
            )
            if llm_note:
                header = f"{header}\nSituating Summary: {llm_note}"

        contextualized_text = f"{header}\n\n{chunk.text}"
        # Only inherit paper Methods metadata on Experimental/Results/Abstract/Table chunks for filtering
        if chunk.canonical_section in {"Experimental Methods", "Results & Discussion", "Abstract", "Conclusions"}:
            filter_meta = _merge_tag_metadata(
                chunk_meta, methods_meta, has_experimental_table=is_table
            )
        else:
            filter_meta = chunk_meta

        contextual_chunks.append(
            ContextualChunk(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                chunk_type=chunk.chunk_type,
                paper_id=chunk.paper_id,
                doi=chunk.doi,
                title=chunk.title,
                publication_year=chunk.publication_year,
                canonical_section=chunk.canonical_section,
                section_path=list(chunk.section_path),
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                page_numbers=list(chunk.page_numbers),
                element_ids=list(chunk.element_ids),
                table_ids=list(chunk.table_ids),
                table_labels=list(chunk.table_labels),
                figure_ids=list(chunk.figure_ids),
                figure_labels=list(chunk.figure_labels),
                row_indices=list(chunk.row_indices),
                enrichment_mode=enrichment_mode,
                llm_enrichment_note=llm_note,
                context_header=header,
                contextualized_text=contextualized_text,
                raw_chunk_text=chunk.text,
                verbatim_text=chunk.verbatim_text,
                chunk_metadata=chunk_meta,
                paper_methods_metadata=methods_meta,
                filter_metadata=filter_meta,
                token_estimate=estimate_tokens(contextualized_text),
                char_count=len(contextualized_text),
                overlap_prev_chunk_id=chunk.overlap_prev_chunk_id,
                overlap_char_count=chunk.overlap_char_count,
            )
        )
    return contextual_chunks


def contextual_chunk_to_payload(chunk: ContextualChunk) -> dict[str, object]:
    """Serialize ``ContextualChunk`` into a filterable Qdrant payload (lowercase tag arrays)."""
    fm = chunk.filter_metadata
    extra = {
        "enrichment_mode": chunk.enrichment_mode,
        "feedstocks": [s.lower() for s in fm.feedstocks],
        "catalysts": [s.lower() for s in fm.catalysts],
        "solvents": [s.lower() for s in fm.solvents],
        "reactor_types": [s.lower() for s in fm.reactor_types],
        "temperatures": list(fm.temperatures),
        "pressures": list(fm.pressures),
        "durations": list(fm.durations),
        "yield_bases": list(fm.yield_bases),
        "has_experimental_table": fm.has_experimental_table,
        "chunk_catalysts": [s.lower() for s in chunk.chunk_metadata.catalysts],
        "chunk_feedstocks": [s.lower() for s in chunk.chunk_metadata.feedstocks],
    }
    tracked_proxy = TrackedChunk(
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        chunk_type=chunk.chunk_type,
        paper_id=chunk.paper_id,
        doi=chunk.doi,
        title=chunk.title,
        publication_year=chunk.publication_year,
        canonical_section=chunk.canonical_section,
        section_path=chunk.section_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        page_numbers=chunk.page_numbers,
        element_ids=chunk.element_ids,
        table_ids=chunk.table_ids,
        table_labels=chunk.table_labels,
        figure_ids=chunk.figure_ids,
        figure_labels=chunk.figure_labels,
        row_indices=chunk.row_indices,
        text=chunk.raw_chunk_text,
        verbatim_text=chunk.verbatim_text,
        token_estimate=chunk.token_estimate,
        char_count=len(chunk.raw_chunk_text),
        overlap_prev_chunk_id=chunk.overlap_prev_chunk_id,
        overlap_char_count=chunk.overlap_char_count,
    )
    return chunk_to_payload(
        tracked_proxy,
        indexed_text=chunk.contextualized_text,
        context_header=chunk.context_header,
        extra_metadata=extra,
    )


def save_contextual_chunks_jsonl(chunks: Iterable[ContextualChunk], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")
            count += 1
    return count


def load_contextual_chunks_jsonl(jsonl_path: Path) -> list[ContextualChunk]:
    chunks: list[ContextualChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                chunks.append(ContextualChunk.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid ContextualChunk at {jsonl_path}:{line_no}: {exc}") from exc
    return chunks


class ContextualHybridIndexer:
    """Hybrid dense (``BAAI/bge-m3``) + BM25 sparse Qdrant indexer & retriever."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: LocalQdrantStore | None = None,
        encoder: DenseEncoderProtocol | None = None,
        bm25_encoder: BM25SparseEncoder | None = None,
        collection_name: str = CONTEXTUAL_COLLECTION,
        bm25_state_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name
        self._owns_store = store is None
        self.store = store or LocalQdrantStore(self.settings.resolved_qdrant_path)
        self.encoder: DenseEncoderProtocol = encoder or BgeM3DenseEncoder(settings=self.settings)
        self.bm25_state_path = bm25_state_path or (
            self.settings.resolved_processed_chunks_dir / DEFAULT_BM25_STATE_FILENAME
        )
        self.bm25: BM25SparseEncoder | None = bm25_encoder

    def _ensure_bm25_loaded(self) -> BM25SparseEncoder:
        if self.bm25 is not None and self.bm25.is_fitted:
            return self.bm25
        if self.bm25_state_path.exists():
            self.bm25 = BM25SparseEncoder.load(self.bm25_state_path)
            return self.bm25
        raise RuntimeError(
            f"BM25 state file not found at {self.bm25_state_path}. "
            "Run `python scripts/build_indexes.py --mode contextual` first."
        )

    def index_chunks(
        self,
        chunks: Sequence[ContextualChunk],
        *,
        recreate: bool = False,
        batch_size: int = 8,
    ) -> int:
        if not chunks:
            logger.warning("No contextual chunks provided to index into %r.", self.collection_name)
            return 0
        texts = [c.contextualized_text for c in chunks]
        dense_vecs = self.encoder.encode_documents(texts, batch_size=batch_size)
        dense_dim = len(dense_vecs[0])

        bm25 = BM25SparseEncoder().fit(texts)
        sparse_vecs = bm25.encode_documents(texts)
        bm25.save(self.bm25_state_path)
        self.bm25 = bm25

        self.store.ensure_collection(
            self.collection_name,
            dense_dim=dense_dim,
            enable_sparse=True,
            recreate=recreate,
        )
        chunk_ids = [c.chunk_id for c in chunks]
        payloads = [contextual_chunk_to_payload(c) for c in chunks]
        count = self.store.upsert_points(
            collection_name=self.collection_name,
            chunk_ids=chunk_ids,
            dense_vectors=dense_vecs,
            payloads=payloads,
            sparse_vectors=sparse_vecs,
        )
        logger.info(
            "Indexed %d contextual chunks into hybrid Qdrant collection %r (BM25 saved to %s).",
            count,
            self.collection_name,
            self.bm25_state_path,
        )
        return count

    def retrieve_hybrid(
        self,
        query: str,
        *,
        top_k: int = 8,
        prefetch_k: int = 20,
        search_filter: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not self.store.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Collection {self.collection_name!r} does not exist in {self.store.path}. "
                "Run `python scripts/build_indexes.py --mode contextual` first."
            )
        bm25 = self._ensure_bm25_loaded()
        dense_q = self.encoder.encode_query(query)
        sparse_q = bm25.encode_query(query)
        return self.store.search_hybrid_rrf(
            collection_name=self.collection_name,
            dense_vector=dense_q,
            sparse_vector=sparse_q,
            top_k=top_k,
            prefetch_k=prefetch_k,
            search_filter=search_filter,
        )

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> "ContextualHybridIndexer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
