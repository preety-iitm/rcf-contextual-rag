"""Upgraded Module 5: Evidence-Grounded Retrieval & Structured QA Pipeline (`v2_structured_hybrid`).

Key upgrades over `v1`:
1. **Auto Paper-Entity Detection & Hard Filtering**: detects specific paper
   author + year, DOI, or `paper_id` mentioned in the query (matched against
   all 27 indexed papers) and automatically scopes Qdrant retrieval to that
   paper unless the user manually set a `paper_id` filter in the sidebar.
2. **Guaranteed Table + Experimental Section Retrieval**: when querying a
   specific paper for conditions/yields/superlatives, guarantees at least 2
   `table`/`table_row_group` slots and 1 `Experimental Methods` slot inside
   `top_k` (if available) alongside top semantic/BM25 prose chunks.
3. **Structured `PaperMethodsCard` + `ExperimentRecord` Injection** (Contextual
   RAG ONLY — Conventional RAG stays strictly chunk-only for fair comparison):
   injects `[STRUCTURED METHODS CARD]` (including extracted `stirring_speed`,
   e.g. `750 rpm`) and `[STRUCTURED EXPERIMENT RECORDS]` (sorted by
   `monomer_yield_val` desc) right alongside the Top-K Qdrant evidence chunks.
4. **H2-Free Atmosphere Rule**: explicitly treats `N2`, `Ar`, `He`, and
   `autogenous` atmospheres as `H2-free` when answering H2-free queries.
5. **Cache Version Bump**: uses `prompt_version="v2_structured_hybrid"` so
   stale pre-upgrade SQLite cache entries are bypassed.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.contextual.contextualizer import CONTEXTUAL_COLLECTION, DEFAULT_BM25_STATE_PATH
from src.llm.client import FreeTierLLMClient, build_default_providers
from src.retrieval.embeddings import (
    BM25SparseEncoder,
    BgeM3DenseEncoder,
    DenseEncoderProtocol,
    resolve_torch_device,
)
from src.retrieval.reranker import MAX_CPU_RERANK_CANDIDATES, RerankerProtocol, build_reranker
from src.retrieval.vector_store import LocalQdrantStore, RetrievedChunk, SearchFilter
from src.schemas.chunk import PreprocessedDocument
from src.schemas.document import NOT_REPORTED
from src.schemas.experiment import ExperimentRecord, PaperMethodsCard

logger = logging.getLogger(__name__)

CACHE_VERSION = "v2_structured_hybrid"

_STRUCTURED_QUERY_RE = re.compile(
    r"\b(?:yield|monomer|oil|selectivity|delignification|conversion|condition|reactor|"
    r"stir(?:ring)?|rpm|catalyst|solvent|compare|comparison|highest|maximum|max|"
    r"lowest|min|best|top|most|optimal|h2[- ]?free|hydrogen[- ]?free)\b",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]]+)", re.IGNORECASE)
_RPM_RE = re.compile(r"\b(\d{2,5}\s*rpm)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20[0-2]\d|199\d)\b")

EVIDENCE_QA_SYSTEM_PROMPT = """You are a rigorous scientific literature intelligence engine for biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF).

Non-negotiable rules:
1. Answer STRICTLY from the provided Qdrant evidence chunks AND any [STRUCTURED METHODS CARD] / [STRUCTURED EXPERIMENT RECORDS] blocks. Never invent or infer missing values — use "Not Reported".
2. Map EVERY reported numerical value to its exact EXP_ID and source element inline:
   [Paper Title / Author Year, DOI, p. X, Table/Fig Y, Entry Z, EXP_ID]
   (Never merge separate experimental runs!)
3. When answering "H2-free" or "without external H2" queries, explicitly treat `N2`, `Ar`, `He`, and `autogenous` atmospheres as **H2-free**, and EXCLUDE runs using external `H2` gas.
4. When answering superlative queries ("highest", "maximum", "best", "lowest"), check EVERY row in `[STRUCTURED EXPERIMENT RECORDS]` matching the requested constraint (e.g., H2-free only) before selecting the winner.
5. NEVER compare two yields directly without explicitly stating each yield's `yield_basis` if they differ (and state the shared basis when they match).
6. Separate reported experimental values from interpretive commentary clearly, and flag any missing data or discrepancies.
"""


class GroundedAnswer(BaseModel):
    """Structured output returned by ``EvidenceGroundedQAPipeline`` (`v2_structured_hybrid`)."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    linked_experiment_ids: list[str] = Field(default_factory=list)
    distinct_yield_bases_in_context: list[str] = Field(default_factory=list)
    basis_warning: str | None = None
    auto_detected_paper_ids: list[str] = Field(default_factory=list)
    structured_methods_injected: bool = False
    structured_records_count: int = 0
    cache_version: str = CACHE_VERSION
    llm_provider: str = "none"
    llm_model: str = "none"
    provider_used: str = "none"
    llm_cached: bool = False
    cache_hit: bool = False
    retrieve_s: float = Field(default=0.0, ge=0.0)
    rerank_s: float = Field(default=0.0, ge=0.0)
    llm_s: float = Field(default=0.0, ge=0.0)
    total_s: float = Field(default=0.0, ge=0.0)


def _load_paper_registry(settings: Settings) -> list[dict[str, object]]:
    """Build lightweight metadata index across all parsed/extracted papers for auto-detection."""
    entries: list[dict[str, object]] = []
    chunks_dir = settings.resolved_processed_chunks_dir
    extracted_dir = settings.resolved_extracted_dir
    if not chunks_dir.exists():
        return entries

    for pre_path in sorted(chunks_dir.glob("*_preprocessed.json")):
        pid = pre_path.name[: -len("_preprocessed.json")]
        doi = ""
        year: int | None = None
        title = ""
        author_tokens: set[str] = set()

        mc_path = extracted_dir / f"{pid}_methods_card.json"
        if mc_path.exists():
            try:
                mc = PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8"))
                doi = mc.doi or ""
                year = mc.year
                title = mc.paper_title or ""
            except Exception:
                pass

        if not doi or not year or not title:
            try:
                pre = PreprocessedDocument.model_validate_json(pre_path.read_text(encoding="utf-8"))
                doi = doi or pre.doi or ""
                year = year or pre.publication_year
                title = title or pre.title or ""
            except Exception:
                pass

        # Extract likely author surnames from paper_id tokens (e.g., "brienza")
        for tok in re.split(r"[_-]+", pid.lower()):
            if len(tok) >= 4 and tok.isalpha() and tok not in {
                "chemsuschem", "sust", "chem", "engg", "green", "nature", "commun",
                "catal", "today", "advances", "toward", "lignin", "reductive",
                "catalytic", "fractionation", "biomass", "wheat", "straw",
                "sugarcane", "bagasse", "hydrogen", "donor", "free", "biphasic",
                "zeolite", "assisted", "molybdenum", "catalyzed", "effects",
                "metal", "sites", "reaction", "mechani", "rational", "highly",
                "choice", "impacts", "differences", "acid", "task", "specific",
                "different", "catalysts", "efficient", "conversion", "integrating",
                "confirming", "hemicellulose", "bifunctional", "mos2", "jacs",
                "bite", "jece", "fpt", "rsc", "acs", "rce", "sef",
                "catalyst", "catalysts", "support", "supports", "depolymerization",
                "outcomes", "outcome", "monophenols", "phenolic", "monomers",
                "monomer", "valorization", "organosolv", "corn", "stover",
                "poplar", "pine", "wood", "woody", "ethanol", "methanol",
                "supercritical", "flow", "through", "reactor", "batch",
                "natural", "variants", "predict", "role", "development",
                "biorefinery", "retention", "extension", "shape", "selective",
                "overcoming", "recondensation", "integrated", "components",
                "herbaceous", "water", "mixtures", "without", "external",
                "upgradation", "cyclic", "alcohols", "production", "solvents",
                "solvent", "acid", "sites", "mild", "high", "low", "loaded",
                "process", "study", "studies", "corpus", "using", "from",
                "with", "into", "under", "toward", "based", "assisted",
                "choice", "impacts", "aromatic", "selectivity", "yields",
                "yield", "carbon", "nanotube", "supported", "ruthenium",
                "cobalt", "molybdenum", "palladium", "platinum", "nickel",
                "aluminum", "sulfate", "zeolite", "glucose", "cellulose",
                "lignocellulose", "lignocellulosic", "fragmentation",
                "hydrogenolysis", "unveiling", "mechanism", "rational",
                "dispersed", "efficient", "extremely", "primary", "monolignols",
                "derivatives", "impact", "sources", "progress", "influence",
                "differences", "ratio", "between", "across", "during",
                "presence", "absence", "aqueous", "liquid", "solid",
                "fractions", "isolated", "biooil", "carbohydrate", "alcohol",
            }:
                author_tokens.add(tok)

        entries.append(
            {
                "paper_id": pid,
                "doi": doi.lower().strip(),
                "year": year,
                "title": title,
                "author_tokens": author_tokens,
            }
        )
    return entries


def detect_mentioned_paper_ids(query: str, settings: Settings) -> list[str]:
    """Detect specific paper DOI, `paper_id`, or author+year referenced in `query`."""
    q_low = query.lower()
    registry = _load_paper_registry(settings)
    if not registry:
        return []

    # 1. Exact DOI match (highest confidence)
    doi_hits: list[str] = []
    for m in _DOI_RE.finditer(q_low):
        d_tok = m.group(1).rstrip(".").lower()
        for entry in registry:
            e_doi = str(entry["doi"])
            if e_doi and e_doi != "not reported" and d_tok in e_doi:
                doi_hits.append(str(entry["paper_id"]))
    if doi_hits:
        return list(dict.fromkeys(doi_hits))

    # 2. Exact paper_id substring match
    pid_hits = [str(e["paper_id"]) for e in registry if str(e["paper_id"]).lower() in q_low]
    if pid_hits:
        return list(dict.fromkeys(pid_hits))

    # 3. Author surname + year match (e.g., "Brienza et al. (2023)", "Brienza 2023")
    # Skip hard single-paper scoping when the query explicitly asks to compare
    # a named paper against OTHER studies in the corpus.
    if re.search(
        r"\b(?:other\s+(?:studies|papers)|at\s+least\s+\w+\s+other|compared?\s+(?:to|with)\s+other)\b",
        q_low,
    ):
        return []
    q_years = {int(y) for y in _YEAR_RE.findall(query)}
    author_year_hits: list[str] = []
    for entry in registry:
        e_year = entry["year"]
        tokens: set[str] = entry["author_tokens"]  # type: ignore[assignment]
        matched_tok = any(re.search(rf"\b{re.escape(tok)}\b", q_low) for tok in tokens)
        if matched_tok and (not q_years or (e_year is not None and int(e_year) in q_years)):
            author_year_hits.append(str(entry["paper_id"]))
    return list(dict.fromkeys(author_year_hits))


def _extract_stirring_speed(methods_card: PaperMethodsCard, settings: Settings) -> str:
    """Extract stirring speed (e.g., `750 rpm`) deterministically from Methods text."""
    m = _RPM_RE.search(methods_card.methods_verbatim_excerpt or "")
    if m:
        return m.group(1).strip()
    pre_path = settings.resolved_processed_chunks_dir / f"{methods_card.paper_id}_preprocessed.json"
    if pre_path.exists():
        try:
            pre = PreprocessedDocument.model_validate_json(pre_path.read_text(encoding="utf-8"))
            for ch in pre.chunks:
                if ch.canonical_section == "Experimental Methods":
                    mm = _RPM_RE.search(ch.text)
                    if mm:
                        return mm.group(1).strip()
        except Exception:
            pass
    return NOT_REPORTED


def _load_structured_context(
    settings: Settings,
    *,
    matched_paper_ids: Sequence[str],
    search_filter: SearchFilter | None,
) -> tuple[str, bool, int, list[str], list[str]]:
    """Load matching `PaperMethodsCard`(s) + `ExperimentRecord` table for Contextual RAG."""
    extracted_dir = settings.resolved_extracted_dir
    jsonl_path = extracted_dir / "experiments.jsonl"

    cards: list[PaperMethodsCard] = []
    target_pids = list(matched_paper_ids) or (
        list(search_filter.paper_ids) if (search_filter and search_filter.paper_ids) else []
    )
    if target_pids:
        for pid in target_pids:
            mc_path = extracted_dir / f"{pid}_methods_card.json"
            if mc_path.exists():
                try:
                    cards.append(PaperMethodsCard.model_validate_json(mc_path.read_text(encoding="utf-8")))
                except Exception:
                    continue

    all_recs: list[ExperimentRecord] = []
    if jsonl_path.exists():
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = ExperimentRecord.model_validate_json(line)
            except Exception:
                continue
            if target_pids and rec.provenance.paper_id not in target_pids:
                continue
            if search_filter:
                if search_filter.feedstock_names and rec.biomass_feedstock.feedstock_name not in search_filter.feedstock_names:
                    continue
                if search_filter.active_metals and rec.catalyst_properties.active_metal not in search_filter.active_metals:
                    continue
                if search_filter.catalyst_names and rec.catalyst_properties.catalyst_name not in search_filter.catalyst_names:
                    continue
                if search_filter.pretreatment_applied is not None and rec.pretreatment.pretreatment_applied != search_filter.pretreatment_applied:
                    continue
                if search_filter.reactor_type_names and rec.reactor_configuration.reactor_type not in search_filter.reactor_type_names:
                    continue
            all_recs.append(rec)

    # Sort by monomer_yield_val descending (None last) so superlative queries see winners first
    all_recs.sort(
        key=lambda r: (
            0 if r.experimental_outcomes.monomer_yield_val is not None else 1,
            -(r.experimental_outcomes.monomer_yield_val or 0.0),
        )
    )
    # Include ALL rows when scoped to a single paper; cap at 25 for cross-paper queries
    if len(target_pids) != 1:
        all_recs = all_recs[:25]

    blocks: list[str] = []
    if cards:
        mc_lines = ["[STRUCTURED METHODS CARD]"]
        for c in cards:
            rpm = _extract_stirring_speed(c, settings)
            mc_lines.extend(
                [
                    f"- Paper: {c.paper_title} | paper_id={c.paper_id} | DOI={c.doi} | Year={c.year or NOT_REPORTED} | Methods pages={c.methods_page_refs}",
                    f"  Feedstock: {c.biomass_feedstock.feedstock_name} ({c.biomass_feedstock.feedstock_class}, particle_size={c.biomass_feedstock.particle_size}, lignin={c.biomass_feedstock.lignin_content_raw})",
                    f"  Pretreatment: applied={c.pretreatment.pretreatment_applied} | technique={c.pretreatment.technique}",
                    f"  Catalyst: {c.catalyst_properties.catalyst_name} (active_metal={c.catalyst_properties.active_metal}, support={c.catalyst_properties.support_material}, loading={c.catalyst_properties.metal_loading_raw})",
                    f"  Reactor: {c.reactor_configuration.reactor_type} | mode={c.reactor_configuration.operating_mode} | reactor_volume={c.reactor_configuration.reactor_volume_raw} | stirring_speed={rpm}",
                    f"  Baseline Conditions: T={c.baseline_reaction_conditions.temperature_raw} | P={c.baseline_reaction_conditions.pressure_raw} | Gas={c.baseline_reaction_conditions.gas_atmosphere} | Solvent={c.baseline_reaction_conditions.solvent_composition} | Time={c.baseline_reaction_conditions.reaction_time_raw} | Cat:Biomass={c.baseline_reaction_conditions.catalyst_to_biomass_ratio_raw} ({c.baseline_reaction_conditions.catalyst_to_biomass_ratio})",
                    f"  Default Yield Basis: {c.default_yield_basis}",
                    f"  Yield Formula: {c.yield_calculation_formula}",
                    f"  Methods Verbatim Excerpt: {c.methods_verbatim_excerpt[:600]}",
                ]
            )
        blocks.append("\n".join(mc_lines))

    exp_ids: list[str] = [r.experiment_id for r in all_recs]
    bases: list[str] = list(
        dict.fromkeys(
            r.experimental_outcomes.yield_basis
            for r in all_recs
            if r.experimental_outcomes.yield_basis and r.experimental_outcomes.yield_basis != NOT_REPORTED
        )
    )
    if all_recs:
        tbl_lines = [
            "[STRUCTURED EXPERIMENT RECORDS] (sorted by monomer_yield_val descending; N2/Ar/He/autogenous = H2-free)",
            "| EXP_ID | Source (Page) | Gas | Solvent | T (°C) | P (raw) | t (h) | Oil Yield (raw) | Monomer Yield (raw) | Yield Basis |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in all_recs:
            short_id = re.search(r"(EXP_\d+)$", r.experiment_id)
            eid_disp = short_id.group(1) if short_id else r.experiment_id
            tbl_lines.append(
                f"| {eid_disp} | {r.provenance.source_element} (p.{r.provenance.page_number}) | "
                f"{r.reaction_conditions.gas_atmosphere} | {r.reaction_conditions.solvent_composition} | "
                f"{r.reaction_conditions.temperature_c if r.reaction_conditions.temperature_c is not None else r.reaction_conditions.temperature_raw} | "
                f"{r.reaction_conditions.pressure_raw} | "
                f"{r.reaction_conditions.reaction_time_h if r.reaction_conditions.reaction_time_h is not None else r.reaction_conditions.reaction_time_raw} | "
                f"{r.experimental_outcomes.lignin_oil_yield_raw} | {r.experimental_outcomes.monomer_yield_raw} | "
                f"{r.experimental_outcomes.yield_basis} |"
            )
        blocks.append("\n".join(tbl_lines))

    return "\n\n".join(blocks), bool(cards), len(all_recs), exp_ids, bases


def format_enriched_evidence(chunks: Sequence[RetrievedChunk]) -> str:
    """Format full enriched chunk (prefix + raw text + experiment_ids + DOI/page/table)."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        exp_ids = ch.metadata.get("experiment_ids") or []
        exp_str = ", ".join(str(x) for x in exp_ids) if exp_ids else "Not Reported"
        y_basis = ch.metadata.get("yield_basis", "Not Reported")
        pages = f"p. {ch.page_start}" if ch.page_start == ch.page_end else f"pp. {ch.page_start}-{ch.page_end}"
        ref = ", ".join(ch.table_labels or ch.figure_labels) or ch.canonical_section
        header = (
            f"=== Evidence {idx} | title={ch.title} | DOI={ch.doi} | {pages} | "
            f"source={ref} | type={ch.chunk_type} | EXP_IDs=[{exp_str}] | yield_basis={y_basis} | score={ch.score:.4f} ==="
        )
        blocks.append(f"{header}\n{ch.text}")
    return "\n\n".join(blocks)


class EvidenceGroundedQAPipeline:
    """Hybrid Dense (Qwen3-Embedding-0.6B) + BM25 + Reranked + Structured-Context QA."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: LocalQdrantStore | None = None,
        encoder: DenseEncoderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        llm_client: FreeTierLLMClient | None = None,
        collection_name: str = CONTEXTUAL_COLLECTION,
        bm25_state_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name
        self._owns_store = store is None
        self.store = store or LocalQdrantStore(self.settings.resolved_qdrant_path)
        self.encoder = encoder or BgeM3DenseEncoder(settings=self.settings)
        self.reranker = reranker or build_reranker(self.settings)
        self.bm25_state_path = bm25_state_path or (
            self.settings.resolved_processed_chunks_dir / DEFAULT_BM25_STATE_PATH
        )
        self._owns_llm = llm_client is None
        self.llm = llm_client or FreeTierLLMClient(
            settings=self.settings,
            providers=build_default_providers(self.settings),
        )

    def _effective_filter(
        self,
        query: str,
        search_filter: SearchFilter | None,
    ) -> tuple[SearchFilter | None, list[str]]:
        """Auto-scope to detected paper(s) unless the user manually set `paper_ids`."""
        if search_filter and search_filter.paper_ids:
            return search_filter, []
        detected = detect_mentioned_paper_ids(query, self.settings)
        if not detected:
            return search_filter, []
        eff = (
            search_filter.model_copy(update={"paper_ids": detected})
            if search_filter is not None
            else SearchFilter(paper_ids=detected)
        )
        return eff, detected

    def _search_subset(
        self,
        dense_q: list[float],
        bm25: BM25SparseEncoder | None,
        query: str,
        *,
        limit: int,
        search_filter: SearchFilter | None,
        use_hybrid: bool,
    ) -> list[RetrievedChunk]:
        if use_hybrid and bm25 is not None:
            sparse_q = bm25.encode_query(query)
            return self.store.search_hybrid_rrf(
                collection_name=self.collection_name,
                dense_vector=dense_q,
                sparse_vector=sparse_q,
                top_k=limit,
                prefetch_k=max(limit, 12),
                search_filter=search_filter,
            )
        return self.store.search_dense(
            collection_name=self.collection_name,
            query_vector=dense_q,
            top_k=limit,
            search_filter=search_filter,
        )

    def _ensure_table_and_methods_slots(
        self,
        ranked_chunks: list[RetrievedChunk],
        *,
        dense_q: list[float],
        bm25: BM25SparseEncoder | None,
        query: str,
        eff_filter: SearchFilter,
        top_k: int,
        use_hybrid: bool,
    ) -> list[RetrievedChunk]:
        """Guarantee >=2 table chunks and >=1 Experimental Methods chunk when paper-scoped."""
        if top_k < 3 or not eff_filter.paper_ids:
            return ranked_chunks[:top_k]

        want_tables = 2
        want_methods = 1

        chosen: list[RetrievedChunk] = []
        seen_ids: set[str] = set()

        def _add(ch: RetrievedChunk) -> None:
            if ch.chunk_id not in seen_ids and len(chosen) < top_k:
                seen_ids.add(ch.chunk_id)
                chosen.append(ch)

        # 1. Pick best table chunks from ranked pool first, else query Qdrant explicitly
        tbl_pool = [c for c in ranked_chunks if c.chunk_type in {"table", "table_row_group"}]
        if len(tbl_pool) < want_tables:
            tbl_filter = eff_filter.model_copy(update={"chunk_types": ["table", "table_row_group"]})
            extra_tbls = self._search_subset(
                dense_q, bm25, query, limit=6, search_filter=tbl_filter, use_hybrid=use_hybrid
            )
            for et in extra_tbls:
                if et.chunk_id not in {t.chunk_id for t in tbl_pool}:
                    tbl_pool.append(et)
        for ch in tbl_pool[:want_tables]:
            _add(ch)

        # 2. Pick best Experimental Methods chunk
        meth_pool = [
            c for c in ranked_chunks
            if "experimental" in c.canonical_section.lower() or "methods" in c.canonical_section.lower()
        ]
        if len(meth_pool) < want_methods:
            meth_filter = eff_filter.model_copy(update={"canonical_sections": ["Experimental Methods"]})
            extra_meth = self._search_subset(
                dense_q, bm25, query, limit=3, search_filter=meth_filter, use_hybrid=use_hybrid
            )
            for em in extra_meth:
                if em.chunk_id not in {m.chunk_id for m in meth_pool}:
                    meth_pool.append(em)
        for ch in meth_pool[:want_methods]:
            _add(ch)

        # 3. Fill remaining Top-K slots with best remaining prose/evidence chunks
        for ch in ranked_chunks:
            _add(ch)
            if len(chosen) >= top_k:
                break
        return chosen

    def retrieve_with_timings(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        use_hybrid: bool = True,
        use_reranker: bool = True,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Return ``(chunks, retrieve_s, rerank_s)`` with auto paper filter & guaranteed slots."""
        t0 = time.perf_counter()
        eff_filter, _ = self._effective_filter(query, search_filter)
        dense_q = self.encoder.encode_query(query)
        device = resolve_torch_device(self.settings.embedding_device)
        prefetch = max(top_k, MAX_CPU_RERANK_CANDIDATES) if device == "cpu" else max(25, top_k * 5)
        fetch_k = prefetch if use_reranker else top_k

        bm25 = (
            BM25SparseEncoder.load(self.bm25_state_path)
            if (use_hybrid and self.bm25_state_path.exists())
            else None
        )
        cands = self._search_subset(
            dense_q, bm25, query, limit=fetch_k, search_filter=eff_filter, use_hybrid=use_hybrid
        )
        retrieve_s = time.perf_counter() - t0

        rerank_s = 0.0
        if use_reranker and cands:
            capped = cands[: max(top_k, MAX_CPU_RERANK_CANDIDATES)] if device == "cpu" else cands
            t_rr0 = time.perf_counter()
            ranked = self.reranker.rerank(query, capped, top_k=max(top_k, len(capped)))
            rerank_s = time.perf_counter() - t_rr0
        else:
            ranked = cands

        if eff_filter is not None and eff_filter.paper_ids and _STRUCTURED_QUERY_RE.search(query):
            chunks = self._ensure_table_and_methods_slots(
                ranked,
                dense_q=dense_q,
                bm25=bm25,
                query=query,
                eff_filter=eff_filter,
                top_k=top_k,
                use_hybrid=use_hybrid,
            )
        else:
            chunks = ranked[:top_k]

        return chunks, round(retrieve_s, 3), round(rerank_s, 3)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        use_hybrid: bool = True,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        chunks, _, _ = self.retrieve_with_timings(
            query,
            top_k=top_k,
            search_filter=search_filter,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )
        return chunks

    def ask(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        max_tokens: int = 8192,
        use_cache: bool = True,
        include_model_in_cache_key: bool = False,
        max_retries: int | None = None,
        timeout_seconds: float | None = None,
        first_attempt_timeout_seconds: float | None = None,
    ) -> GroundedAnswer:
        t_total0 = time.perf_counter()
        eff_filter, auto_pids = self._effective_filter(query, search_filter)
        chunks, retrieve_s, rerank_s = self.retrieve_with_timings(
            query,
            top_k=top_k,
            search_filter=eff_filter,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )

        # Structured PaperMethodsCard + ExperimentRecord injection (Contextual RAG ONLY)
        structured_block = ""
        methods_injected = False
        struct_count = 0
        struct_exp_ids: list[str] = []
        struct_bases: list[str] = []
        if _STRUCTURED_QUERY_RE.search(query):
            structured_block, methods_injected, struct_count, struct_exp_ids, struct_bases = (
                _load_structured_context(
                    self.settings,
                    matched_paper_ids=auto_pids,
                    search_filter=eff_filter,
                )
            )

        if not chunks and not structured_block:
            return GroundedAnswer(
                query=query,
                answer="Not Reported — no evidence chunks or structured records matched this query and filter.",
                auto_detected_paper_ids=auto_pids,
                cache_version=CACHE_VERSION,
                retrieve_s=retrieve_s,
                rerank_s=rerank_s,
                llm_s=0.0,
                total_s=round(time.perf_counter() - t_total0, 3),
            )

        linked_ids = list(
            dict.fromkeys(
                [
                    *struct_exp_ids,
                    *(
                        str(eid)
                        for ch in chunks
                        for eid in (ch.metadata.get("experiment_ids") or [])
                    ),
                ]
            )
        )
        bases = list(
            dict.fromkeys(
                [
                    *struct_bases,
                    *(
                        str(ch.metadata.get("yield_basis"))
                        for ch in chunks
                        if ch.metadata.get("yield_basis") and str(ch.metadata.get("yield_basis")) != "Not Reported"
                    ),
                ]
            )
        )
        basis_warning = (
            f"Multiple yield bases present in retrieved context ({'; '.join(bases)}); "
            "do not compare numerical yields without explicitly stating each basis."
            if len(bases) > 1
            else None
        )

        evidence_str = format_enriched_evidence(chunks)
        prompt_parts = [f"Question:\n{query}"]
        if structured_block:
            prompt_parts.append(structured_block)
        prompt_parts.append(f"Retrieved Qdrant Evidence Chunks (compact contextual prefix + raw text):\n{evidence_str}")
        prompt_parts.append(
            "Instructions: Answer strictly from the structured records and evidence chunks above. "
            "Cite EVERY numerical claim as [Paper Title / Author Year, DOI, p. X, Table/Fig Y, Entry Z, EXP_ID]. "
            "Treat N2 / Ar / He / autogenous atmospheres as H2-free and EXCLUDE external H2 runs when answering H2-free queries. "
            "State yield_basis explicitly whenever citing or comparing yields, mark absent data as \"Not Reported\", "
            "and separate reported facts from interpretations."
        )
        prompt = "\n\n".join(prompt_parts)

        t_llm0 = time.perf_counter()
        resp = self.llm.generate_text(
            prompt=prompt,
            system_prompt=EVIDENCE_QA_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            prompt_version=CACHE_VERSION,
            use_cache=use_cache,
            include_model_in_cache_key=include_model_in_cache_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            first_attempt_timeout_seconds=first_attempt_timeout_seconds,
        )
        llm_s = round(time.perf_counter() - t_llm0, 3)
        total_s = round(time.perf_counter() - t_total0, 3)
        return GroundedAnswer(
            query=query,
            answer=resp.content,
            retrieved_chunks=chunks,
            linked_experiment_ids=linked_ids,
            distinct_yield_bases_in_context=bases,
            basis_warning=basis_warning,
            auto_detected_paper_ids=auto_pids,
            structured_methods_injected=methods_injected,
            structured_records_count=struct_count,
            cache_version=CACHE_VERSION,
            llm_provider=resp.provider,
            llm_model=resp.model,
            provider_used=resp.model,
            llm_cached=resp.cached,
            cache_hit=resp.cached,
            retrieve_s=retrieve_s,
            rerank_s=rerank_s,
            llm_s=llm_s,
            total_s=total_s,
        )

    def close(self) -> None:
        if self._owns_store:
            self.store.close()
        if self._owns_llm:
            self.llm.close()

    def __enter__(self) -> "EvidenceGroundedQAPipeline":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
