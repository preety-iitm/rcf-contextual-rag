"""Module 5: Metadata-aware hybrid retrieval, cross-encoder reranking, and
citation-enforcing Scientific QA Engine.

Every answer enforces:
1. Strict separation between ``reported_values`` (with units, calculation basis,
   run identifier, Paper ID, DOI, page number, table/section ref, and verbatim quote)
   and ``interpretive_notes``.
2. Explicit ``missing_or_conflicting_flags`` for ``"Not Reported"`` fields or
   conflicting experimental claims across runs/papers.
3. Deterministic post-generation citation & verbatim-quote audit verifying every
   claim against the actual retrieved chunks (never silently hiding unverified claims).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.llm.client import FreeTierLLMClient
from src.rag.contextual import (
    CONTEXTUAL_COLLECTION,
    ContextualHybridIndexer,
    extract_experimental_tags,
)
from src.retrieval.reranker import RerankerProtocol, build_reranker
from src.retrieval.vector_store import RetrievedChunk, SearchFilter
from src.schemas.document import NOT_REPORTED

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\[[^\[\]|]+\|[^\[\]|]+\|[^\[\]|]*p\.?\s*\d+[^\[\]]*\]", re.IGNORECASE)
_YIELD_PARAM_RE = re.compile(
    r"\b(?:yield|monomer|oil|selectivity|conversion|delignification)\b",
    re.IGNORECASE,
)
_TABLE_SEEKING_RE = re.compile(
    r"\b(?:yield|monomer|compare|comparison|highest|lowest|best|screening|"
    r"selectivity|delignification|conversion|table|run|loading|distribution)\b",
    re.IGNORECASE,
)

QA_SYSTEM_PROMPT = """You are a rigorous scientific literature intelligence engine specializing in biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF).

Non-negotiable rules:
1. Answer STRICTLY from the provided source chunks. Never invent, extrapolate, or fill in missing values — use "Not Reported".
2. Never merge separate experiments/runs from the same paper into a single value.
3. Preserve exact units AND calculation basis for every yield/selectivity percentage (e.g., "wt% on Klason lignin" vs. "wt% on dry biomass"). If the basis is missing, set calculation_basis to "Not Reported" and flag it.
4. Every claim in `reported_values` MUST include an exact `verbatim_quote` copied directly from the supporting source chunk (no paraphrasing inside quotes), plus accurate `paper_id`, `doi`, `page_number`, and `source_ref` (e.g., "Table 1" or "Section 2.2").
5. Cite inline in `answer` using `[paper_id | DOI | p.X | Table/Section]`.
6. Put analytical commentary ONLY in `interpretive_notes` — never mix interpretations into `reported_values`.
7. Flag missing data, omitted table entries, missing bases, or conflicting values explicitly in `missing_or_conflicting_flags`.
"""


class ReportedClaim(BaseModel):
    """Single atomic reported experimental value backed by verbatim provenance."""

    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(min_length=1)
    value_with_unit: str = Field(min_length=1)
    calculation_basis: str = Field(default=NOT_REPORTED)
    experiment_or_run: str = Field(default=NOT_REPORTED)
    paper_id: str = Field(min_length=1)
    doi: str = Field(default=NOT_REPORTED)
    page_number: int = Field(ge=1)
    source_ref: str = Field(default=NOT_REPORTED)
    verbatim_quote: str = Field(min_length=1)


class _StructuredQADraft(BaseModel):
    """Internal LLM output schema validated strictly via Pydantic v2."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    reported_values: list[ReportedClaim] = Field(default_factory=list)
    interpretive_notes: list[str] = Field(default_factory=list)
    missing_or_conflicting_flags: list[str] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)


class ClaimVerificationResult(BaseModel):
    """Deterministic audit verdict for one ``ReportedClaim``."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(ge=0)
    parameter: str
    paper_id: str
    page_number: int
    paper_matched: bool
    page_matched: bool
    quote_matched: bool
    basis_present: bool
    verified: bool
    issues: list[str] = Field(default_factory=list)


class CitationAudit(BaseModel):
    """Aggregate deterministic grounding audit attached to every QA response."""

    model_config = ConfigDict(extra="forbid")

    total_claims: int = Field(ge=0)
    verified_claims: int = Field(ge=0)
    unverified_claim_issues: list[str] = Field(default_factory=list)
    citation_tag_count: int = Field(ge=0)
    all_cited_papers_in_context: bool = True
    basis_reported_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    grounding_score: float = Field(default=1.0, ge=0.0, le=1.0)
    claim_results: list[ClaimVerificationResult] = Field(default_factory=list)


class ScientificQAResponse(BaseModel):
    """Final user-facing grounded scientific QA response."""

    model_config = ConfigDict(extra="forbid")

    query: str
    pipeline: str = "contextual_hybrid_reranked_qa"
    answer: str
    reported_values: list[ReportedClaim] = Field(default_factory=list)
    interpretive_notes: list[str] = Field(default_factory=list)
    missing_or_conflicting_flags: list[str] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    applied_filter: SearchFilter | None = None
    reranker_backend: str = "none"
    reranker_model: str = "none"
    citation_audit: CitationAudit
    llm_provider: str
    llm_model: str
    llm_cached: bool = False
    llm_fallback_used: bool = False
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    rerank_latency_ms: float = Field(default=0.0, ge=0.0)
    generation_latency_ms: float = Field(default=0.0, ge=0.0)


def _normalize_for_match(text: str) -> str:
    """Normalize whitespace, Markdown pipes, and minor punctuation for substring audit."""
    s = text.lower()
    s = s.replace("|", " ")
    s = re.sub(r"[*_`\"“”‘’]+", " ", s)
    s = re.sub(r"[-–—]+", "-", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _quote_found_in_chunk(quote: str, chunk: RetrievedChunk) -> bool:
    q_norm = _normalize_for_match(quote)
    if not q_norm:
        return False
    haystacks = [
        _normalize_for_match(chunk.verbatim_text),
        _normalize_for_match(chunk.text),
    ]
    if any(q_norm in hay for hay in haystacks):
        return True
    # Also support ellipsis-abbreviated quotes ("... ") by verifying every >=10-char segment
    if "..." in quote:
        segments = [_normalize_for_match(seg) for seg in quote.split("...") if len(seg.strip()) >= 8]
        if segments and all(any(seg in hay for hay in haystacks) for seg in segments):
            return True
    # For table rows, check token-level containment when row cells are cited as "Ru/C ... 44.2"
    q_tokens = [tok for tok in re.split(r"\s+", q_norm) if len(tok) >= 2]
    if chunk.chunk_type in {"table", "table_row_group"} and len(q_tokens) >= 2:
        combined = " ".join(haystacks)
        hits = sum(1 for tok in q_tokens if tok in combined)
        if hits / float(len(q_tokens)) >= 0.9:
            return True
    return False


def verify_citations(
    answer_text: str,
    reported_values: Sequence[ReportedClaim],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> CitationAudit:
    """Audit every reported claim and inline citation against retrieved context chunks."""
    chunks_by_paper: dict[str, list[RetrievedChunk]] = {}
    for ch in retrieved_chunks:
        chunks_by_paper.setdefault(ch.paper_id, []).append(ch)

    tag_count = len(_CITATION_TAG_RE.findall(answer_text))
    claim_results: list[ClaimVerificationResult] = []
    issues: list[str] = []
    all_papers_ok = True
    yield_total = 0
    yield_with_basis = 0

    for idx, claim in enumerate(reported_values):
        paper_chunks = chunks_by_paper.get(claim.paper_id, [])
        paper_matched = bool(paper_chunks)
        page_matched = any(claim.page_number in ch.page_numbers for ch in paper_chunks)
        quote_matched = any(
            _quote_found_in_chunk(claim.verbatim_quote, ch)
            for ch in paper_chunks
            if claim.page_number in ch.page_numbers
        ) or any(_quote_found_in_chunk(claim.verbatim_quote, ch) for ch in paper_chunks)

        is_yield_param = bool(_YIELD_PARAM_RE.search(claim.parameter))
        basis_present = claim.calculation_basis.strip().lower() not in {"", "not reported", "n/r", "unknown", "none"}
        if is_yield_param:
            yield_total += 1
            if basis_present:
                yield_with_basis += 1

        claim_issues: list[str] = []
        if not paper_matched:
            all_papers_ok = False
            claim_issues.append(f"Claim #{idx + 1} ({claim.parameter}): paper_id {claim.paper_id!r} not in retrieved context.")
        if paper_matched and not page_matched:
            claim_issues.append(
                f"Claim #{idx + 1} ({claim.parameter}): page {claim.page_number} not in retrieved pages for {claim.paper_id!r}."
            )
        if not quote_matched:
            claim_issues.append(
                f"Claim #{idx + 1} ({claim.parameter}): verbatim_quote not found in retrieved text for {claim.paper_id!r}."
            )
        if is_yield_param and not basis_present and claim.value_with_unit.strip().lower() != "not reported":
            claim_issues.append(
                f"Claim #{idx + 1} ({claim.parameter}): missing explicit yield/selectivity calculation_basis."
            )

        verified = paper_matched and page_matched and quote_matched
        claim_results.append(
            ClaimVerificationResult(
                claim_index=idx,
                parameter=claim.parameter,
                paper_id=claim.paper_id,
                page_number=claim.page_number,
                paper_matched=paper_matched,
                page_matched=page_matched,
                quote_matched=quote_matched,
                basis_present=basis_present,
                verified=verified,
                issues=claim_issues,
            )
        )
        issues.extend(claim_issues)

    total = len(reported_values)
    verified_n = sum(1 for r in claim_results if r.verified)
    grounding_score = (verified_n / float(total)) if total > 0 else (1.0 if tag_count > 0 or not answer_text else 0.0)
    basis_ratio = (yield_with_basis / float(yield_total)) if yield_total > 0 else 1.0

    return CitationAudit(
        total_claims=total,
        verified_claims=verified_n,
        unverified_claim_issues=issues,
        citation_tag_count=tag_count,
        all_cited_papers_in_context=all_papers_ok,
        basis_reported_ratio=round(basis_ratio, 3),
        grounding_score=round(grounding_score, 3),
        claim_results=claim_results,
    )


def infer_query_filter(
    query: str,
    user_filter: SearchFilter | None = None,
    *,
    auto_filter: bool = False,
) -> SearchFilter | None:
    """Optionally augment a user filter with explicit chemical tags in ``query``.

    ``auto_filter`` defaults to ``False`` to avoid hurting recall on comparative
    questions where discussion chunks may omit an explicit tag.
    """
    if not auto_filter:
        return user_filter
    tags = extract_experimental_tags(query)
    base = user_filter.model_copy(deep=True) if user_filter else SearchFilter()
    if not base.catalysts and tags.catalysts:
        base.catalysts = list(tags.catalysts)
    if not base.feedstocks and tags.feedstocks:
        base.feedstocks = list(tags.feedstocks)
    if not base.solvents and tags.solvents:
        base.solvents = list(tags.solvents)
    has_any = bool(
        base.paper_ids
        or base.canonical_sections
        or base.chunk_types
        or base.table_labels
        or base.feedstocks
        or base.catalysts
        or base.solvents
        or base.reactor_types
        or base.has_experimental_table is not None
        or base.year_min is not None
        or base.year_max is not None
        or base.extra_match
    )
    return base if has_any else None


def detect_table_seeking_query(query: str) -> bool:
    """Return True when the query likely benefits from wider hybrid candidate prefetch."""
    return bool(_TABLE_SEEKING_RE.search(query))


def format_contextual_sources_for_prompt(chunks: Sequence[RetrievedChunk]) -> str:
    """Format reranked chunks with full context header, raw/verbatim content, and IDs."""
    parts: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        pages = (
            f"p.{ch.page_start}"
            if ch.page_start == ch.page_end
            else f"pp.{ch.page_start}-{ch.page_end}"
        )
        loc = ", ".join(ch.table_labels) if ch.table_labels else ch.canonical_section
        header = (
            f"Source {idx} | chunk_id={ch.chunk_id} | paper_id={ch.paper_id} | "
            f"DOI={ch.doi} | {pages} | source_ref={loc} | chunk_type={ch.chunk_type} | "
            f"score={ch.score:.4f} | mode={ch.retrieval_mode}"
        )
        parts.append(f"{header}\n{ch.text}")
    return "\n\n========================================\n\n".join(parts)


class ScientificQAEngine:
    """End-to-end Contextual Hybrid Retrieval + Reranking + Citation-Audited QA Engine."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        indexer: ContextualHybridIndexer | None = None,
        reranker: RerankerProtocol | None = None,
        llm_client: FreeTierLLMClient | None = None,
        collection_name: str = CONTEXTUAL_COLLECTION,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_indexer = indexer is None
        self.indexer = indexer or ContextualHybridIndexer(
            settings=self.settings,
            collection_name=collection_name,
        )
        self.reranker: RerankerProtocol = reranker or build_reranker(self.settings)
        self._llm_client = llm_client
        self._owns_llm = False

    def _get_llm(self) -> FreeTierLLMClient:
        if self._llm_client is None:
            self._llm_client = FreeTierLLMClient(settings=self.settings)
            self._owns_llm = True
        return self._llm_client

    def retrieve_and_rerank(
        self,
        query: str,
        *,
        top_k: int = 5,
        prefetch_k: int = 20,
        search_filter: SearchFilter | None = None,
        auto_filter: bool = False,
    ) -> tuple[list[RetrievedChunk], SearchFilter | None, float, float]:
        """Run hybrid dense+BM25 RRF retrieval followed by local cross-encoder reranking."""
        applied_filter = infer_query_filter(query, search_filter, auto_filter=auto_filter)
        effective_prefetch = max(prefetch_k, top_k * 4)
        if detect_table_seeking_query(query):
            effective_prefetch = max(effective_prefetch, 25)

        t0 = time.perf_counter()
        candidates = self.indexer.retrieve_hybrid(
            query=query,
            top_k=effective_prefetch,
            prefetch_k=effective_prefetch,
            search_filter=applied_filter,
        )
        ret_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
        rerank_ms = (time.perf_counter() - t1) * 1000.0
        return reranked, applied_filter, round(ret_ms, 2), round(rerank_ms, 2)

    def ask(
        self,
        query: str,
        *,
        top_k: int = 5,
        prefetch_k: int = 20,
        search_filter: SearchFilter | None = None,
        auto_filter: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 8192,
    ) -> ScientificQAResponse:
        """Answer a domain research question with structured provenance and citation audit."""
        reranked, applied_filter, ret_ms, rerank_ms = self.retrieve_and_rerank(
            query=query,
            top_k=top_k,
            prefetch_k=prefetch_k,
            search_filter=search_filter,
            auto_filter=auto_filter,
        )

        if not reranked:
            empty_audit = CitationAudit(
                total_claims=0,
                verified_claims=0,
                citation_tag_count=0,
                all_cited_papers_in_context=True,
                basis_reported_ratio=1.0,
                grounding_score=1.0,
            )
            return ScientificQAResponse(
                query=query,
                answer="Not Reported — no source chunks matched your query and filters.",
                missing_or_conflicting_flags=["No matching chunks retrieved from index."],
                retrieved_chunks=[],
                applied_filter=applied_filter,
                reranker_backend=self.reranker.backend_name,
                reranker_model=self.reranker.model_name,
                citation_audit=empty_audit,
                llm_provider="none",
                llm_model="none",
                retrieval_latency_ms=ret_ms,
                rerank_latency_ms=rerank_ms,
                generation_latency_ms=0.0,
            )

        sources_text = format_contextual_sources_for_prompt(reranked)
        user_prompt = (
            f"Research Question:\n{query}\n\n"
            f"Retrieved & Reranked Scientific Sources:\n{sources_text}\n\n"
            "Return a single JSON object matching this exact structure:\n"
            "{\n"
            '  "answer": "Concise grounded scientific answer with inline [paper_id | DOI | p.X | Table/Section] citations.",\n'
            '  "reported_values": [\n'
            "    {\n"
            '      "parameter": "e.g. Lignin monomer yield",\n'
            '      "value_with_unit": "e.g. 44.2 wt% (or Not Reported)",\n'
            '      "calculation_basis": "e.g. wt% on Klason lignin basis (or Not Reported)",\n'
            '      "experiment_or_run": "e.g. R1 (Ru/C)",\n'
            '      "paper_id": "exact paper_id from Source header",\n'
            '      "doi": "exact DOI from Source header",\n'
            '      "page_number": 2,\n'
            '      "source_ref": "e.g. Table 1",\n'
            '      "verbatim_quote": "EXACT verbatim substring from the Source text"\n'
            "    }\n"
            "  ],\n"
            '  "interpretive_notes": ["Clearly labeled interpretive remark, or empty list"],\n'
            '  "missing_or_conflicting_flags": ["Explicit note on any Not Reported / missing basis / conflicting values"],\n'
            '  "cited_source_ids": ["exact chunk_id values used"]\n'
            "}"
        )

        llm = self._get_llm()
        t2 = time.perf_counter()
        draft, llm_resp = llm.generate_structured(
            prompt=user_prompt,
            schema=_StructuredQADraft,
            system_prompt=QA_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_version="scientific_qa_v1",
        )
        gen_ms = (time.perf_counter() - t2) * 1000.0

        audit = verify_citations(
            answer_text=draft.answer,
            reported_values=draft.reported_values,
            retrieved_chunks=reranked,
        )
        if audit.unverified_claim_issues:
            logger.warning(
                "Citation audit flagged %d issue(s) for query %r.",
                len(audit.unverified_claim_issues),
                query,
            )

        return ScientificQAResponse(
            query=query,
            answer=draft.answer,
            reported_values=draft.reported_values,
            interpretive_notes=draft.interpretive_notes,
            missing_or_conflicting_flags=draft.missing_or_conflicting_flags,
            cited_source_ids=draft.cited_source_ids,
            retrieved_chunks=reranked,
            applied_filter=applied_filter,
            reranker_backend=self.reranker.backend_name,
            reranker_model=self.reranker.model_name,
            citation_audit=audit,
            llm_provider=llm_resp.provider,
            llm_model=llm_resp.model,
            llm_cached=llm_resp.cached,
            llm_fallback_used=llm_resp.fallback_used,
            retrieval_latency_ms=ret_ms,
            rerank_latency_ms=rerank_ms,
            generation_latency_ms=round(gen_ms, 2),
        )

    def close(self) -> None:
        if self._owns_indexer:
            self.indexer.close()
        if self._owns_llm and self._llm_client is not None:
            self._llm_client.close()

    def __enter__(self) -> "ScientificQAEngine":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
