"""Upgraded Module 4: Contextual Chunk Enrichment & Qdrant Payload Indexing.

Features:
- Injects Pass-1 ``PaperMethodsCard`` and Pass-2 ``ExperimentRecord`` metadata
  into a structured natural-language ``contextual_prefix`` prepended before
  embedding (while preserving untouched ``raw_text`` and ``verbatim_text``).
- Enforces the **strict same-experiment guardrail**:
  * A single experiment's catalyst/conditions/yield are bound together ONLY when
    the chunk unambiguously references that single run.
  * When a chunk covers multiple runs (e.g., a multi-row screening table or
    comparative Results paragraph), it lists the compared entities and IDs
    without binding one yield to one catalyst.
- Creates local disk Qdrant payload indexes on:
  ``paper_id``, ``doi``, ``section``, ``feedstock_name``,
  ``pretreatment_applied``, ``active_metal``, ``catalyst_name``,
  ``reactor_type``, ``yield_basis``, ``experiment_ids``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models

from src.config import Settings, get_settings
from src.retrieval.embeddings import BM25SparseEncoder, BgeM3DenseEncoder, DenseEncoderProtocol
from src.retrieval.vector_store import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, LocalQdrantStore
from src.schemas.chunk import PreprocessedDocument, TrackedChunk
from src.schemas.document import NOT_REPORTED
from src.schemas.experiment import ExperimentRecord, PaperMethodsCard

logger = logging.getLogger(__name__)

CONTEXTUAL_COLLECTION = "rcf_contextual"
DEFAULT_BM25_STATE_PATH = "bm25_contextual_state.json"

PAYLOAD_INDEX_FIELDS: tuple[tuple[str, models.PayloadSchemaType], ...] = (
    ("paper_id", models.PayloadSchemaType.KEYWORD),
    ("doi", models.PayloadSchemaType.KEYWORD),
    ("section", models.PayloadSchemaType.KEYWORD),
    ("feedstock_name", models.PayloadSchemaType.KEYWORD),
    ("pretreatment_applied", models.PayloadSchemaType.BOOL),
    ("active_metal", models.PayloadSchemaType.KEYWORD),
    ("catalyst_name", models.PayloadSchemaType.KEYWORD),
    ("reactor_type", models.PayloadSchemaType.KEYWORD),
    ("yield_basis", models.PayloadSchemaType.KEYWORD),
    ("experiment_ids", models.PayloadSchemaType.KEYWORD),
)


class EnrichedChunk(BaseModel):
    """Chunk enriched with natural-language ``contextual_prefix`` and experiment links."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    paper_id: str
    doi: str
    section: str
    page_numbers: list[int] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    chunk_type: str
    contextual_prefix: str
    raw_text: str
    verbatim_text: str
    enriched_text: str
    experiment_ids: list[str] = Field(default_factory=list)
    same_experiment_bound: bool = False
    payload: dict[str, Any] = Field(default_factory=dict)


def _dedupe(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        s = (it or "").strip()
        if not s or s == NOT_REPORTED:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _match_experiments_for_chunk(
    chunk: TrackedChunk,
    experiments: Sequence[ExperimentRecord],
) -> tuple[list[ExperimentRecord], bool]:
    """Return ``(matched_experiments, single_run_unambiguous)`` enforcing the guardrail."""
    if not experiments:
        return [], False

    # 1. Exact table / row linkage (highest precision)
    if chunk.chunk_type in {"table", "table_row_group"} and chunk.table_ids:
        t_ids = set(chunk.table_ids)
        row_set = set(chunk.row_indices)
        matched = [
            e
            for e in experiments
            if e.provenance.source_table_id in t_ids
            and (
                chunk.chunk_type == "table"
                or e.provenance.source_row_index is None
                or e.provenance.source_row_index in row_set
            )
        ]
        return matched, (len(matched) == 1)

    # 2. Prose explicitly referencing a Table label
    if chunk.table_labels:
        ref_labels = {lbl.lower() for lbl in chunk.table_labels}
        matched = [
            e
            for e in experiments
            if any(lbl in e.provenance.source_element.lower() for lbl in ref_labels)
        ]
        if matched:
            return matched, (len(matched) == 1)

    # 3. Experimental Methods chunks describe study-wide setup across experiments (no single outcome binding)
    if chunk.canonical_section == "Experimental Methods":
        return list(experiments), False

    # 4. General prose: check if exact experiment source_element mentions occur
    low = chunk.text.lower()
    exact_hits = [
        e
        for e in experiments
        if e.provenance.source_element != NOT_REPORTED
        and e.provenance.source_element.lower() in low
    ]
    if exact_hits:
        return exact_hits, (len(exact_hits) == 1)

    return [], False


def _compact_str(val: str, max_len: int = 34) -> str:
    s = re.sub(r"\s+", " ", (val or "").strip())
    if not s or s == NOT_REPORTED:
        return "NR"
    s = re.sub(r"\s*\([^)]{15,}\)", "", s).strip()
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _compact_basis(val: str) -> str:
    s = (val or "").strip()
    if not s or s == NOT_REPORTED:
        return "NR"
    low = s.lower()
    if "acid-insoluble lignin" in low or "ail" in low:
        return "wt% initial AIL"
    if "klason" in low:
        return "wt% Klason lignin"
    if "dry biomass" in low:
        return "wt% dry biomass"
    return _compact_str(s, 28)


def _compact_exp_range(exp_ids: Sequence[str]) -> str:
    if not exp_ids:
        return "NR"
    shorts: list[str] = []
    nums: list[int] = []
    for eid in exp_ids:
        m = re.search(r"EXP_(\d+)$", eid)
        if m:
            nums.append(int(m.group(1)))
            shorts.append(f"EXP_{m.group(1)}")
        else:
            shorts.append(eid[-12:])
    if len(nums) >= 2 and nums == list(range(nums[0], nums[-1] + 1)):
        return f"EXP_{nums[0]:03d}-EXP_{nums[-1]:03d}"
    if len(shorts) <= 3:
        return ",".join(shorts)
    return f"{shorts[0]}..{shorts[-1]} ({len(shorts)} runs)"


def _short_paper_tag(paper_id: str, year: int | None) -> str:
    # Compact author/journal + year tag (e.g., "Brienza 2023", "CatalToday 2023")
    parts = [p for p in re.split(r"[_-]+", paper_id) if p and not p.isdigit() and len(p) > 2]
    yr = str(year) if year else ""
    if "brienza" in paper_id.lower():
        return f"Brienza {yr}".strip()
    label = " ".join(p.capitalize() for p in parts[:2]) or paper_id[:16]
    return f"{label} {yr}".strip()


def _split_table_caption_and_body(raw_text: str, table_labels: Sequence[str]) -> tuple[str, str]:
    """Extract leading Table caption line cleanly for Table-First embedding order."""
    lines = raw_text.splitlines()
    lbl = table_labels[0] if table_labels else ""
    caption = ""
    body_start = 0
    for idx, line in enumerate(lines[:5]):
        st = line.strip()
        if not st:
            continue
        if st.startswith("|"):
            break
        if re.match(r"^Table\s*\d+", st, re.IGNORECASE):
            caption = st
            body_start = idx + 1
            break
        if st.lower() == "table" and lbl:
            caption = lbl
            body_start = idx + 1
            continue
        if not caption and len(st) < 220:
            caption = f"{lbl}: {st}" if lbl and not st.lower().startswith("table") else st
            body_start = idx + 1
            break
    if not caption and lbl:
        caption = lbl
    body = "\n".join(lines[body_start:]).strip() if body_start > 0 else raw_text
    return caption.strip(), body or raw_text


def _build_contextual_prefix(
    chunk: TrackedChunk,
    methods: PaperMethodsCard,
    matched: Sequence[ExperimentRecord],
    single_bound: bool,
) -> tuple[str, dict[str, Any]]:
    """Build a compact high-signal prefix (<= ~65 tokens) while preserving full payload fields."""
    pages_str = (
        f"p.{chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pp.{chunk.page_start}-{chunk.page_end}"
    )
    src_ref = ", ".join(chunk.table_labels or chunk.figure_labels) or chunk.canonical_section
    exp_ids = [e.experiment_id for e in matched]
    exp_compact = _compact_exp_range(exp_ids)
    paper_tag = _short_paper_tag(chunk.paper_id, methods.year or chunk.publication_year)

    bf = methods.biomass_feedstock
    pt = methods.pretreatment
    cp = methods.catalyst_properties
    rx = methods.reactor_configuration
    brc = methods.baseline_reaction_conditions

    feed_compact = _compact_str(bf.feedstock_name, 22)
    pre_tag = "pretreated" if pt.pretreatment_applied else "native"

    if single_bound and len(matched) == 1:
        e = matched[0]
        ecp, erc, erx, eeo = (
            e.catalyst_properties,
            e.reaction_conditions,
            e.reactor_configuration,
            e.experimental_outcomes,
        )
        cat_compact = _compact_str(ecp.catalyst_name, 16)
        rx_compact = f"{_compact_str(erx.reactor_type, 16)} {_compact_str(erx.reactor_volume_raw, 10)}".strip()
        cond_compact = (
            f"T={_compact_str(erc.temperature_raw, 8)}, P={_compact_str(erc.pressure_raw, 8)}, "
            f"{_compact_str(erc.gas_atmosphere, 6)}, {_compact_str(erc.solvent_composition, 12)}, "
            f"t={_compact_str(erc.reaction_time_raw, 6)}"
        )
        basis_compact = _compact_basis(eeo.yield_basis)
        feedstock_val = e.biomass_feedstock.feedstock_name
        pre_applied = e.pretreatment.pretreatment_applied
        active_metal = ecp.active_metal
        cat_name = ecp.catalyst_name
        rx_type = erx.reactor_type
        y_basis = eeo.yield_basis
    elif matched:
        cats = _dedupe([e.catalyst_properties.catalyst_name for e in matched]) or [cp.catalyst_name]
        metals = _dedupe([e.catalyst_properties.active_metal for e in matched]) or [cp.active_metal]
        gases = _dedupe([e.reaction_conditions.gas_atmosphere for e in matched]) or [brc.gas_atmosphere]
        temps = _dedupe([e.reaction_conditions.temperature_raw for e in matched]) or [brc.temperature_raw]
        press = _dedupe([e.reaction_conditions.pressure_raw for e in matched]) or [brc.pressure_raw]
        times = _dedupe([e.reaction_conditions.reaction_time_raw for e in matched]) or [brc.reaction_time_raw]
        bases = _dedupe([e.experimental_outcomes.yield_basis for e in matched]) or [methods.default_yield_basis]
        rx_types = _dedupe([e.reactor_configuration.reactor_type for e in matched]) or [rx.reactor_type]

        cat_compact = "/".join(_compact_str(c, 10) for c in cats[:3]) + ("…" if len(cats) > 3 else "")
        rx_compact = f"{_compact_str(rx_types[0] if rx_types else rx.reactor_type, 14)} {_compact_str(rx.reactor_volume_raw, 8)}".strip()
        cond_compact = (
            f"T={'/'.join(_compact_str(t, 6) for t in temps[:2])}, "
            f"P={'/'.join(_compact_str(p, 7) for p in press[:2])}, "
            f"{'/'.join(_compact_str(g, 4) for g in gases[:2])}, "
            f"t={'/'.join(_compact_str(tm, 4) for tm in times[:3])}"
        )
        basis_compact = _compact_basis(bases[0] if bases else methods.default_yield_basis)
        feedstock_val = bf.feedstock_name
        pre_applied = pt.pretreatment_applied
        active_metal = metals[0] if len(metals) == 1 else ", ".join(metals)
        cat_name = cats[0] if len(cats) == 1 else ", ".join(cats)
        rx_type = rx_types[0] if rx_types else rx.reactor_type
        y_basis = bases[0] if len(bases) == 1 else ", ".join(bases)
    else:
        cat_compact = _compact_str(cp.catalyst_name, 14)
        rx_compact = f"{_compact_str(rx.reactor_type, 14)} {_compact_str(rx.reactor_volume_raw, 8)}".strip()
        cond_compact = (
            f"T={_compact_str(brc.temperature_raw, 8)}, P={_compact_str(brc.pressure_raw, 8)}, "
            f"{_compact_str(brc.gas_atmosphere, 6)}, t={_compact_str(brc.reaction_time_raw, 6)}"
        )
        basis_compact = _compact_basis(methods.default_yield_basis)
        feedstock_val = bf.feedstock_name
        pre_applied = pt.pretreatment_applied
        active_metal = cp.active_metal
        cat_name = cp.catalyst_name
        rx_type = rx.reactor_type
        y_basis = methods.default_yield_basis

    # Compact high-signal header: strictly 1 line (<= ~65 tokens)
    prefix = (
        f"[{paper_tag} | {src_ref} {pages_str} | {feed_compact} ({pre_tag}) | "
        f"{cat_compact} ({rx_compact}) | {cond_compact} | {basis_compact} | {exp_compact}]"
    )

    # Full verbose 6-category metadata stays inside Qdrant payload (not bloated into vector text)
    payload = {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "chunk_type": chunk.chunk_type,
        "paper_id": chunk.paper_id,
        "paper_title": methods.paper_title,
        "title": methods.paper_title,
        "doi": chunk.doi,
        "publication_year": chunk.publication_year,
        "section": chunk.canonical_section,
        "canonical_section": chunk.canonical_section,
        "section_path": list(chunk.section_path),
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "page_numbers": list(chunk.page_numbers),
        "element_ids": list(chunk.element_ids),
        "table_ids": list(chunk.table_ids),
        "table_labels": list(chunk.table_labels),
        "figure_ids": list(chunk.figure_ids),
        "figure_labels": list(chunk.figure_labels),
        "row_indices": list(chunk.row_indices),
        "feedstock_name": feedstock_val,
        "pretreatment_applied": bool(pre_applied),
        "active_metal": active_metal,
        "catalyst_name": cat_name,
        "reactor_type": rx_type,
        "yield_basis": y_basis,
        "experiment_ids": exp_ids,
        "same_experiment_bound": single_bound,
        "context_header": prefix,
        "raw_chunk_text": chunk.text,
        "verbatim_text": chunk.verbatim_text,
        "text": "",  # populated below with Table-First ordering when chunk_type is table
    }
    return prefix, payload


def contextualize_with_experiments(
    pre_doc: PreprocessedDocument,
    methods_card: PaperMethodsCard,
    experiments: Sequence[ExperimentRecord],
) -> list[EnrichedChunk]:
    """Enrich every ``TrackedChunk`` with compact <=65-token header + Table-First ordering."""
    enriched: list[EnrichedChunk] = []
    for chunk in pre_doc.chunks:
        matched, single_bound = _match_experiments_for_chunk(chunk, experiments)
        prefix, payload = _build_contextual_prefix(chunk, methods_card, matched, single_bound)
        if chunk.chunk_type in {"table", "table_row_group"}:
            caption, body = _split_table_caption_and_body(chunk.text, chunk.table_labels)
            enriched_text = f"{caption}\n{prefix}\n{body}" if caption else f"{prefix}\n{body}"
        else:
            enriched_text = f"{prefix}\n{chunk.text}"
        payload["text"] = enriched_text
        enriched.append(
            EnrichedChunk(
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id,
                doi=chunk.doi,
                section=chunk.canonical_section,
                page_numbers=list(chunk.page_numbers),
                table_labels=list(chunk.table_labels),
                chunk_type=chunk.chunk_type,
                contextual_prefix=prefix,
                raw_text=chunk.text,
                verbatim_text=chunk.verbatim_text,
                enriched_text=enriched_text,
                experiment_ids=[e.experiment_id for e in matched],
                same_experiment_bound=single_bound,
                payload=payload,
            )
        )
    return enriched


def index_enriched_chunks_qdrant(
    enriched_chunks: Sequence[EnrichedChunk],
    *,
    settings: Settings | None = None,
    store: LocalQdrantStore | None = None,
    encoder: DenseEncoderProtocol | None = None,
    collection_name: str = CONTEXTUAL_COLLECTION,
    bm25_state_path: Path | None = None,
    recreate: bool = True,
    batch_size: int = 8,
) -> tuple[int, list[str]]:
    """Embed with ``Qwen/Qwen3-Embedding-0.6B`` + BM25, upsert into Qdrant, and create payload indexes."""
    cfg = settings or get_settings()
    if not enriched_chunks:
        return 0, []

    enc = encoder or BgeM3DenseEncoder(settings=cfg)  # reads settings.embedding_model (Qwen3-Embedding-0.6B)
    texts = [c.enriched_text for c in enriched_chunks]
    dense_vecs = enc.encode_documents(texts, batch_size=batch_size)
    dense_dim = len(dense_vecs[0])

    bm25 = BM25SparseEncoder().fit(texts)
    sparse_vecs = bm25.encode_documents(texts)
    state_file = bm25_state_path or (cfg.resolved_processed_chunks_dir / DEFAULT_BM25_STATE_PATH)
    bm25.save(state_file)

    owns_store = store is None
    st = store or LocalQdrantStore(cfg.resolved_qdrant_path)
    indexed_fields: list[str] = []
    try:
        st.ensure_collection(
            collection_name,
            dense_dim=dense_dim,
            enable_sparse=True,
            recreate=recreate,
        )
        # Create payload indexes on all 10 requested fields (local disk mode logs cleanly if unsupported)
        for field_name, field_type in PAYLOAD_INDEX_FIELDS:
            try:
                st.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
                indexed_fields.append(field_name)
            except Exception as exc:
                logger.info(
                    "Payload index %r skipped in local mode (%s); filtering still works.",
                    field_name,
                    exc,
                )

        count = st.upsert_points(
            collection_name=collection_name,
            chunk_ids=[c.chunk_id for c in enriched_chunks],
            dense_vectors=dense_vecs,
            payloads=[c.payload for c in enriched_chunks],
            sparse_vectors=sparse_vecs,
        )
        return count, indexed_fields
    finally:
        if owns_store:
            st.close()
