"""Verification tests for Module 4: Contextual RAG chunk enrichment
(preserving experiment boundaries) and Qdrant hybrid indexing with experimental metadata.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
from pydantic import SecretStr

from src.config import Settings
from src.ingestion.pdf_parser import ScientificPDFParser
from src.llm.client import FreeTierLLMClient, ProviderConfig
from src.preprocessing.chunker import preprocess_and_chunk_document
from src.rag.contextual import (
    CONTEXTUAL_COLLECTION,
    ContextualHybridIndexer,
    contextualize_document,
    extract_experimental_tags,
    load_contextual_chunks_jsonl,
    save_contextual_chunks_jsonl,
)
from src.retrieval.embeddings import tokenize_scientific_text
from src.retrieval.vector_store import SearchFilter

FIXTURE_PDF = Path(__file__).resolve().parent / "fixtures" / "synthetic_rcf_paper.pdf"


class _DeterministicTestEncoder:
    _VOCAB = (
        "ru/c", "pd/c", "ni/al2o3", "monomers", "lignin", "klason",
        "birch", "sawdust", "methanol", "250", "4.0", "mpa", "autoclave",
        "propylsyringol", "propylguaiacol", "table", "44.2", "28.4", "delignification",
    )

    @property
    def model_name(self) -> str:
        return "deterministic-test-encoder"

    @property
    def embedding_dim(self) -> int:
        return len(self._VOCAB)

    def _embed(self, text: str) -> list[float]:
        toks = set(tokenize_scientific_text(text))
        lower = text.lower()
        raw = [1.0 if (t in toks or t in lower) else 0.05 for t in self._VOCAB]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    def encode_documents(self, texts: Sequence[str], batch_size: int = 8) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._embed(query)


class _FakeSDKClient:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=30, total_tokens=90),
        )


def test_extract_experimental_tags_precision_and_units() -> None:
    sample = (
        "Debarked birch sawdust was reacted in methanol (50 w/v % loading; and/or co-catalyst) "
        "over 5 wt% Ru/C, Pd/C, and 10 wt% Ni/Al2O3 in a Parr batch autoclave at 250 °C, "
        "4.0 MPa H2, for 3 h. Yields are reported as wt% on Klason lignin basis."
    )
    tags = extract_experimental_tags(sample, has_experimental_table=True)
    assert any("birch sawdust" in f for f in tags.feedstocks)
    assert "birch" not in tags.feedstocks  # specific phrase preferred over duplicate bare word
    assert tags.catalysts == ["Ru/C", "Pd/C", "Ni/Al2O3"]
    assert "w/v" not in tags.catalysts
    assert "and/or" not in tags.catalysts
    assert tags.solvents == ["methanol"]
    assert any("batch autoclave" in r for r in tags.reactor_types)
    assert tags.temperatures == ["250 °C"]
    assert tags.pressures == ["4.0 MPa H2"]
    assert tags.durations == ["3 h"]
    assert "wt% on Klason lignin" in tags.yield_bases
    assert tags.has_experimental_table is True

    # Co-solvent must not emit bare duplicates
    cosolv = extract_experimental_tags("Reaction in methanol/water (1:1 v/v) at 200 °C.")
    assert cosolv.solvents == ["methanol/water"]
    assert cosolv.pressures == []
    assert cosolv.catalysts == []


def test_contextualize_preserves_boundaries_and_verbatim_text() -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)
    ctx_chunks = contextualize_document(proc, use_llm=False)

    assert len(ctx_chunks) == len(proc.chunks)
    for raw, ctx in zip(proc.chunks, ctx_chunks):
        assert ctx.chunk_id == raw.chunk_id
        assert ctx.raw_chunk_text == raw.text
        assert ctx.verbatim_text == raw.verbatim_text
        assert ctx.row_indices == raw.row_indices
        assert ctx.enrichment_mode == "deterministic"
        assert ctx.contextualized_text.startswith("[Context]")
        assert ctx.contextualized_text.endswith(raw.text)

    tbl_ctx = next(c for c in ctx_chunks if c.chunk_type == "table")
    assert tbl_ctx.row_indices == [0, 1, 2]
    assert "keep each row as a distinct run" in tbl_ctx.context_header
    assert "check run-specific table values first" in tbl_ctx.context_header
    assert "Ru/C" in tbl_ctx.chunk_metadata.catalysts
    assert "Pd/C" in tbl_ctx.chunk_metadata.catalysts
    assert "Ni/Al2O3" in tbl_ctx.chunk_metadata.catalysts
    assert any("birch sawdust" in f for f in tbl_ctx.paper_methods_metadata.feedstocks)
    assert "methanol" in tbl_ctx.paper_methods_metadata.solvents
    assert "250 °C" in tbl_ctx.paper_methods_metadata.temperatures
    assert "4.0 MPa H2" in tbl_ctx.paper_methods_metadata.pressures
    assert "3 h" in tbl_ctx.paper_methods_metadata.durations


def test_llm_enrichment_and_unconfigured_fallback(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)

    # 1. With mocked LLM provider -> llm_plus_deterministic
    fake_json = (
        '{"situating_context": "Table 1 reports three distinct birch sawdust RCF runs '
        'at 250 °C and 4.0 MPa H2 in methanol over Ru/C, Pd/C, and Ni/Al2O3.", '
        '"experiment_boundary_note": "Three distinct catalyst runs R1-R3."}'
    )
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("g-key"),
        model="gemini-2.5-flash",
        base_url="https://example.invalid/gemini",
    )
    settings_llm = Settings(_env_file=None, llm_cache_path=tmp_path / "llm_ok.sqlite")
    with FreeTierLLMClient(
        settings=settings_llm,
        providers=[provider],
        client_factory=lambda _p, _t: _FakeSDKClient(fake_json),
    ) as client:
        ctx_llm = contextualize_document(proc, llm_client=client, use_llm=True)
    assert all(c.enrichment_mode == "llm_plus_deterministic" for c in ctx_llm)
    assert all("Situating Summary:" in c.context_header for c in ctx_llm)
    assert all(c.verbatim_text == r.verbatim_text for c, r in zip(ctx_llm, proc.chunks))

    # 2. Without configured API keys -> graceful deterministic_fallback
    settings_no_key = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("your_gemini_free_api_key"),
        llm_cache_path=tmp_path / "llm_empty.sqlite",
    )
    with FreeTierLLMClient(settings=settings_no_key) as client_empty:
        ctx_fb = contextualize_document(proc, llm_client=client_empty, use_llm=True)
    assert all(c.enrichment_mode == "deterministic_fallback" for c in ctx_fb)
    assert all(c.llm_enrichment_note is None for c in ctx_fb)


def test_contextual_hybrid_indexing_persistence_and_metadata_filters(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)
    ctx_chunks = contextualize_document(proc, use_llm=False)

    jsonl_path = tmp_path / "contextual_chunks.jsonl"
    bm25_path = tmp_path / "bm25_contextual_state.json"
    assert save_contextual_chunks_jsonl(ctx_chunks, jsonl_path) == len(ctx_chunks)
    reloaded = load_contextual_chunks_jsonl(jsonl_path)
    assert len(reloaded) == len(ctx_chunks)

    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant_db",
        processed_chunks_dir=tmp_path,
    )
    with ContextualHybridIndexer(
        settings=settings,
        encoder=_DeterministicTestEncoder(),
        collection_name=CONTEXTUAL_COLLECTION,
        bm25_state_path=bm25_path,
    ) as indexer:
        n = indexer.index_chunks(reloaded, recreate=True)
        assert n == len(reloaded)
        assert bm25_path.exists()

        # Filter strictly to experimental table chunks matching Ru/C + methanol (case-insensitive)
        hits = indexer.retrieve_hybrid(
            "Ru/C monomer yield 44.2 Klason lignin",
            top_k=5,
            search_filter=SearchFilter(
                catalysts=["Ru/C"],
                solvents=["methanol"],
                has_experimental_table=True,
            ),
        )
        assert len(hits) == 1
        assert hits[0].chunk_type == "table"
        assert hits[0].retrieval_mode == "hybrid_rrf"
        assert hits[0].table_labels == ["Table 1"]
        assert hits[0].row_indices == [0, 1, 2]
        assert hits[0].context_header.startswith("[Context]")

        # Negative filter test: absent catalyst returns 0 hits
        empty_hits = indexer.retrieve_hybrid(
            "Pt/TiO2 monomer yield",
            top_k=5,
            search_filter=SearchFilter(catalysts=["Pt/TiO2"]),
        )
        assert empty_hits == []

    # Reopen indexer from disk without passing bm25_encoder: loads persisted state cleanly
    with ContextualHybridIndexer(
        settings=settings,
        encoder=_DeterministicTestEncoder(),
        collection_name=CONTEXTUAL_COLLECTION,
        bm25_state_path=bm25_path,
    ) as reopened:
        hits2 = reopened.retrieve_hybrid("Ni/Al2O3 28.4 propylguaiacol", top_k=3)
        assert hits2
        assert any("Ni/Al2O3" in h.text for h in hits2)


@pytest.mark.skipif(
    importlib.util.find_spec("docling") is None,
    reason="IBM Docling is not installed.",
)
def test_docling_to_contextual_end_to_end() -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="docling")
    proc = preprocess_and_chunk_document(parsed)
    ctx_chunks = contextualize_document(proc, use_llm=False)

    tbl = next(c for c in ctx_chunks if c.chunk_type == "table")
    assert "Table 1" in tbl.context_header
    assert tbl.filter_metadata.has_experimental_table is True
    assert "Ru/C" in tbl.chunk_metadata.catalysts
    assert "methanol" in tbl.paper_methods_metadata.solvents
    assert "4.0 MPa H2" in tbl.paper_methods_metadata.pressures
    assert "wt% on Klason lignin" in tbl.filter_metadata.yield_bases
