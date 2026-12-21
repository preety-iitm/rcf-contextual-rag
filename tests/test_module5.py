"""Verification tests for Module 5: local cross-encoder reranking,
metadata-aware hybrid retrieval, and citation-audited Scientific QA Engine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from pydantic import SecretStr

from src.config import Settings
from src.ingestion.pdf_parser import ScientificPDFParser
from src.llm.client import FreeTierLLMClient, ProviderConfig
from src.preprocessing.chunker import preprocess_and_chunk_document
from src.rag.contextual import (
    CONTEXTUAL_COLLECTION,
    ContextualHybridIndexer,
    contextualize_document,
)
from src.rag.qa_engine import (
    ReportedClaim,
    ScientificQAEngine,
    infer_query_filter,
    verify_citations,
)
from src.retrieval.embeddings import tokenize_scientific_text
from src.retrieval.reranker import (
    BgeCrossEncoderReranker,
    FlashRankReranker,
    LexicalOverlapReranker,
    build_reranker,
)
from src.retrieval.vector_store import RetrievedChunk, SearchFilter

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
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=120, total_tokens=270),
        )


def _sample_chunk(
    chunk_id: str,
    text: str,
    *,
    paper_id: str = "paper_a",
    page: int = 2,
    chunk_type: str = "table",
    score: float = 0.5,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        retrieval_mode="hybrid_rrf",
        paper_id=paper_id,
        doi="10.1039/D4GC99999X",
        title="Birch RCF",
        publication_year=2024,
        canonical_section="Results & Discussion",
        chunk_type=chunk_type,
        page_start=page,
        page_end=page,
        page_numbers=[page],
        table_labels=["Table 1"] if chunk_type == "table" else [],
        text=text,
        verbatim_text=text,
    )


def test_reranker_factory_and_lexical_fallback_preserves_provenance() -> None:
    s_flash = Settings(_env_file=None, reranker_backend="flashrank")
    s_bge = Settings(_env_file=None, reranker_backend="bge-reranker-v2-m3")
    assert isinstance(build_reranker(s_flash), FlashRankReranker)
    assert isinstance(build_reranker(s_bge), BgeCrossEncoderReranker)

    cands = [
        _sample_chunk("c1", "General introduction about biomass energy.", score=0.9, chunk_type="prose"),
        _sample_chunk(
            "c2",
            "| R1 | Ru/C | 5.0 | 68.5 | 44.2 | 82.0 | Propylsyringol | wt% KL",
            score=0.4,
            chunk_type="table",
        ),
    ]
    reranked = LexicalOverlapReranker().rerank("Ru/C 44.2 Klason monomer", cands, top_k=2)
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].retrieval_mode == "hybrid_rrf+lexical_fallback"
    assert reranked[0].metadata["pre_rerank_rank"] == 2
    assert reranked[0].metadata["pre_rerank_score"] == 0.4


def test_verify_citations_catches_hallucinations_and_missing_basis() -> None:
    chunks = [
        _sample_chunk(
            "c_tbl",
            "| R1 | Ru/C | 5.0 | 68.5 | 44.2 | 82.0 | Propylsyringol |\n"
            "a Yields reported as wt% on Klason lignin (KL) basis.",
            paper_id="paper_a",
            page=2,
            chunk_type="table",
        )
    ]
    claims = [
        # 1. Fully verified
        ReportedClaim(
            parameter="Lignin monomer yield",
            value_with_unit="44.2 wt%",
            calculation_basis="wt% on Klason lignin",
            experiment_or_run="R1 (Ru/C)",
            paper_id="paper_a",
            doi="10.1039/D4GC99999X",
            page_number=2,
            source_ref="Table 1",
            verbatim_quote="| R1 | Ru/C | 5.0 | 68.5 | 44.2 | 82.0 | Propylsyringol |",
        ),
        # 2. Hallucinated paper_id
        ReportedClaim(
            parameter="Lignin oil yield",
            value_with_unit="99.0 wt%",
            calculation_basis="Not Reported",
            paper_id="fake_paper_xyz",
            page_number=5,
            verbatim_quote="completely fabricated claim",
        ),
        # 3. Wrong page + missing basis on real paper
        ReportedClaim(
            parameter="Delignification",
            value_with_unit="82.0%",
            calculation_basis="Not Reported",
            paper_id="paper_a",
            page_number=7,
            verbatim_quote="82.0",
        ),
    ]
    ans = "Monomer yield was 44.2 wt% [paper_a | 10.1039/D4GC99999X | p.2 | Table 1]."
    audit = verify_citations(ans, claims, chunks)
    assert audit.total_claims == 3
    assert audit.verified_claims == 1
    assert audit.citation_tag_count == 1
    assert audit.all_cited_papers_in_context is False
    assert audit.grounding_score == round(1 / 3, 3)
    assert audit.basis_reported_ratio == round(1 / 3, 3)
    assert audit.claim_results[0].verified is True
    assert audit.claim_results[1].paper_matched is False
    assert audit.claim_results[2].page_matched is False
    assert any("missing explicit yield/selectivity calculation_basis" in i for i in audit.unverified_claim_issues)


def test_infer_query_filter_respects_defaults() -> None:
    assert infer_query_filter("birch sawdust over Ru/C in methanol") is None
    inferred = infer_query_filter("birch sawdust over Ru/C in methanol", auto_filter=True)
    assert inferred is not None
    assert "Ru/C" in inferred.catalysts
    assert "methanol" in inferred.solvents
    explicit = SearchFilter(catalysts=["Pd/C"])
    merged = infer_query_filter("birch sawdust over Ru/C in methanol", explicit, auto_filter=True)
    assert merged is not None
    assert merged.catalysts == ["Pd/C"]  # user filter preserved!
    assert "methanol" in merged.solvents


def test_scientific_qa_engine_end_to_end_and_zero_hits(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)
    ctx_chunks = contextualize_document(proc, use_llm=False)
    pid = parsed.metadata.paper_id

    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant_db",
        processed_chunks_dir=tmp_path,
        llm_cache_path=tmp_path / "llm_cache.sqlite",
    )
    tbl_chunk = next(c for c in ctx_chunks if c.chunk_type == "table")
    mock_payload = {
        "answer": (
            f"Over 5.0 wt% Ru/C (Run R1), monomer yield reached 44.2 wt% on Klason lignin basis "
            f"[{pid} | 10.1039/D4GC99999X | p.2 | Table 1]. Run R3 delignification was Not Reported."
        ),
        "reported_values": [
            {
                "parameter": "Lignin monomer yield",
                "value_with_unit": "44.2 wt%",
                "calculation_basis": "wt% on Klason lignin (KL)",
                "experiment_or_run": "R1 (Ru/C)",
                "paper_id": pid,
                "doi": "10.1039/D4GC99999X",
                "page_number": 2,
                "source_ref": "Table 1",
                "verbatim_quote": "R1 | Ru/C | 5.0 | 68.5 | 44.2 | 82.0 | Propylsyringol",
            },
            {
                "parameter": "Delignification",
                "value_with_unit": "Not Reported",
                "calculation_basis": "Not Reported",
                "experiment_or_run": "R3 (Ni/Al2O3)",
                "paper_id": pid,
                "doi": "10.1039/D4GC99999X",
                "page_number": 2,
                "source_ref": "Table 1",
                "verbatim_quote": "R3 | Ni/Al2O3 | 10.0 | 51.0 | 28.4 | Not Reported | Propylguaiacol",
            },
        ],
        "interpretive_notes": ["Ru/C outperformed Pd/C and Ni/Al2O3 under identical methanol conditions."],
        "missing_or_conflicting_flags": ["Run R3 delignification % is Not Reported in Table 1."],
        "cited_source_ids": [tbl_chunk.chunk_id],
    }

    fake_sdk = _FakeSDKClient(json.dumps(mock_payload))
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("g-key"),
        model="gemini-helium",
        base_url="https://example.invalid/gemini",
    )

    with (
        ContextualHybridIndexer(
            settings=settings,
            encoder=_DeterministicTestEncoder(),
            collection_name=CONTEXTUAL_COLLECTION,
            bm25_state_path=tmp_path / "bm25_contextual_state.json",
        ) as indexer,
        FreeTierLLMClient(
            settings=settings,
            providers=[provider],
            client_factory=lambda _p, _t: fake_sdk,
        ) as llm,
    ):
        indexer.index_chunks(ctx_chunks, recreate=True)
        qa = ScientificQAEngine(
            settings=settings,
            indexer=indexer,
            reranker=LexicalOverlapReranker(),
            llm_client=llm,
        )
        res = qa.ask(
            "Compare Ru/C monomer yield and flag missing data in R3.",
            top_k=5,
            search_filter=SearchFilter(catalysts=["Ru/C"]),
        )
        assert res.citation_audit.verified_claims == 2
        assert res.citation_audit.grounding_score == 1.0
        assert res.citation_audit.all_cited_papers_in_context is True
        assert res.reranker_backend == "lexical_fallback"
        assert res.missing_or_conflicting_flags
        assert res.interpretive_notes

        # Zero-hit filter skips LLM call completely
        empty_res = qa.ask(
            "Yield over Pt/TiO2?",
            search_filter=SearchFilter(catalysts=["Pt/TiO2"]),
        )
        assert empty_res.llm_provider == "none"
        assert "Not Reported" in empty_res.answer
        assert fake_sdk.calls == 1  # zero extra LLM call!
