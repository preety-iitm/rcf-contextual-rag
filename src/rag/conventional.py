"""Module 3: Conventional RAG Baseline (dense-only ``BAAI/bge-m3`` + Qdrant local disk).

Purposefully uses raw ``TrackedChunk`` text, single-stage dense cosine retrieval,
and NO contextual header enrichment, NO BM25 sparse fusion, and NO reranking so
Module 7 can benchmark Contextual RAG against a fair apples-to-apples baseline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.llm.client import (
    INTERACTIVE_MAX_RETRIES,
    INTERACTIVE_TIMEOUT_SECONDS,
    FreeTierLLMClient,
)
from src.retrieval.embeddings import BgeM3DenseEncoder, DenseEncoderProtocol
from src.retrieval.vector_store import (
    LocalQdrantStore,
    RetrievedChunk,
    SearchFilter,
    chunk_to_payload,
)
from src.schemas.chunk import TrackedChunk

logger = logging.getLogger(__name__)

CONVENTIONAL_COLLECTION = "rcf_conventional"

CONVENTIONAL_SYSTEM_PROMPT = """You are a scientific literature assistant specializing in biomass valorization, lignin depolymerization, and reductive catalytic fractionation (RCF).

Non-negotiable rules:
1. Answer STRICTLY from the provided source chunks. If a parameter or value is absent, write "Not Reported".
2. Never invent, extrapolate, or merge separate experimental runs from the same paper.
3. Preserve exact units and calculation basis of every yield or selectivity percentage (e.g., wt% on Klason lignin vs. wt% on dry biomass).
4. Cite every factual statement inline using the exact bracket format: [paper_id | DOI | p.X | Table/Section].
5. Explicitly distinguish reported experimental values from interpretive notes, and flag any missing or conflicting data.
"""


class ConventionalRAGAnswer(BaseModel):
    """Structured answer object produced by the Conventional RAG baseline."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    pipeline: str = "conventional_rag"
    collection_name: str = CONVENTIONAL_COLLECTION
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    llm_provider: str
    llm_model: str
    provider_used: str = "none"
    llm_cached: bool = False
    cache_hit: bool = False
    llm_fallback_used: bool = False
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    generation_latency_ms: float = Field(default=0.0, ge=0.0)
    retrieve_s: float = Field(default=0.0, ge=0.0)
    rerank_s: float = Field(default=0.0, ge=0.0)
    llm_s: float = Field(default=0.0, ge=0.0)
    total_s: float = Field(default=0.0, ge=0.0)


def load_chunks_jsonl(jsonl_path: Path) -> list[TrackedChunk]:
    """Load and validate ``TrackedChunk`` records from a JSONL file."""
    chunks: list[TrackedChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                chunks.append(TrackedChunk.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid TrackedChunk at {jsonl_path}:{line_no}: {exc}") from exc
    return chunks


def format_context_for_prompt(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit provenance tags for grounded generation."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        pages = (
            f"p.{ch.page_start}"
            if ch.page_start == ch.page_end
            else f"pp.{ch.page_start}-{ch.page_end}"
        )
        loc = ", ".join(ch.table_labels) if ch.table_labels else ch.canonical_section
        header = (
            f"Source {idx} [{ch.paper_id} | DOI: {ch.doi} | {pages} | {loc} | "
            f"chunk_id: {ch.chunk_id} | score: {ch.score:.4f}]"
        )
        blocks.append(f"{header}\n{ch.text}")
    return "\n\n---\n\n".join(blocks)


class ConventionalRAGPipeline:
    """Baseline dense-only RAG pipeline backed by local Qdrant and ``FreeTierLLMClient``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: LocalQdrantStore | None = None,
        encoder: DenseEncoderProtocol | None = None,
        llm_client: FreeTierLLMClient | None = None,
        collection_name: str = CONVENTIONAL_COLLECTION,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name
        self._owns_store = store is None
        self.store = store or LocalQdrantStore(self.settings.resolved_qdrant_path)
        self.encoder: DenseEncoderProtocol = encoder or BgeM3DenseEncoder(settings=self.settings)
        self._llm_client = llm_client
        self._owns_llm = False

    def _get_llm(self) -> FreeTierLLMClient:
        if self._llm_client is None:
            self._llm_client = FreeTierLLMClient(settings=self.settings)
            self._owns_llm = True
        return self._llm_client

    def index_chunks(
        self,
        chunks: Sequence[TrackedChunk],
        *,
        recreate: bool = False,
        batch_size: int = 8,
    ) -> int:
        """Embed raw ``TrackedChunk.text`` and upsert dense vectors into local Qdrant."""
        if not chunks:
            logger.warning("No chunks provided to index into %r.", self.collection_name)
            return 0
        texts = [c.text for c in chunks]
        dense_vecs = self.encoder.encode_documents(texts, batch_size=batch_size)
        dense_dim = len(dense_vecs[0])
        self.store.ensure_collection(
            self.collection_name,
            dense_dim=dense_dim,
            enable_sparse=False,
            recreate=recreate,
        )
        chunk_ids = [c.chunk_id for c in chunks]
        payloads = [chunk_to_payload(c) for c in chunks]
        count = self.store.upsert_points(
            collection_name=self.collection_name,
            chunk_ids=chunk_ids,
            dense_vectors=dense_vecs,
            payloads=payloads,
        )
        logger.info("Indexed %d chunks into %r (dense-only).", count, self.collection_name)
        return count

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Dense cosine similarity retrieval over the Conventional RAG collection."""
        if not self.store.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Collection {self.collection_name!r} does not exist in {self.store.path}. "
                "Run `python scripts/build_indexes.py --mode conventional` first."
            )
        q_vec = self.encoder.encode_query(query)
        return self.store.search_dense(
            collection_name=self.collection_name,
            query_vector=q_vec,
            top_k=top_k,
            search_filter=search_filter,
        )

    def answer(
        self,
        query: str,
        *,
        top_k: int = 5,
        search_filter: SearchFilter | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        use_cache: bool = True,
        include_model_in_cache_key: bool = False,
        max_retries: int | None = None,
        timeout_seconds: float | None = None,
        first_attempt_timeout_seconds: float | None = None,
    ) -> ConventionalRAGAnswer:
        """Retrieve dense top-k chunks and synthesize a cited scientific answer."""
        t0 = time.perf_counter()
        hits = self.retrieve(query, top_k=top_k, search_filter=search_filter)
        t_ret = time.perf_counter()
        ret_ms = (t_ret - t0) * 1000.0

        if not hits:
            total_s = round(time.perf_counter() - t0, 3)
            return ConventionalRAGAnswer(
                query=query,
                answer="Not Reported — no relevant source chunks were retrieved from the index.",
                collection_name=self.collection_name,
                retrieved_chunks=[],
                llm_provider="none",
                llm_model="none",
                retrieval_latency_ms=round(ret_ms, 2),
                generation_latency_ms=0.0,
                retrieve_s=round(ret_ms / 1000.0, 3),
                rerank_s=0.0,
                llm_s=0.0,
                total_s=total_s,
            )

        context_str = format_context_for_prompt(hits)
        user_prompt = (
            f"Research Question:\n{query}\n\n"
            f"Retrieved Sources:\n{context_str}\n\n"
            "Instructions: Answer strictly from the retrieved sources above. Preserve exact "
            "units and yield/selectivity basis, never merge separate experimental runs, mark "
            'missing values as "Not Reported", and cite every claim inline as '
            "[paper_id | DOI | p.X | Table/Section]."
        )

        llm = self._get_llm()
        t1 = time.perf_counter()
        resp = llm.generate_text(
            prompt=user_prompt,
            system_prompt=CONVENTIONAL_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_version="conventional_rag_v1",
            use_cache=use_cache,
            include_model_in_cache_key=include_model_in_cache_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            first_attempt_timeout_seconds=first_attempt_timeout_seconds,
        )
        t2 = time.perf_counter()
        gen_ms = (t2 - t1) * 1000.0

        return ConventionalRAGAnswer(
            query=query,
            answer=resp.content,
            collection_name=self.collection_name,
            retrieved_chunks=hits,
            llm_provider=resp.provider,
            llm_model=resp.model,
            provider_used=resp.model,
            llm_cached=resp.cached,
            cache_hit=resp.cached,
            llm_fallback_used=resp.fallback_used,
            retrieval_latency_ms=round(ret_ms, 2),
            generation_latency_ms=round(gen_ms, 2),
            retrieve_s=round(ret_ms / 1000.0, 3),
            rerank_s=0.0,
            llm_s=round(gen_ms / 1000.0, 3),
            total_s=round(t2 - t0, 3),
        )

    def close(self) -> None:
        if self._owns_store:
            self.store.close()
        if self._owns_llm and self._llm_client is not None:
            self._llm_client.close()

    def __enter__(self) -> "ConventionalRAGPipeline":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
