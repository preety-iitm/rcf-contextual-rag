"""Verification tests for Module 3: free-tier LLM client, SQLite cache,
BM25 + dense encoder contracts, local Qdrant store, and Conventional RAG baseline.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
from pydantic import BaseModel, SecretStr

from scripts.build_indexes import main as build_indexes_main
from src.config import Settings
from src.ingestion.pdf_parser import ScientificPDFParser
from src.llm.client import (
    FreeTierLLMClient,
    NoConfiguredProviderError,
    ProviderConfig,
    build_default_providers,
    extract_json_object,
    is_configured_api_key,
)
from src.preprocessing.chunker import preprocess_and_chunk_document
from src.rag.conventional import (
    CONVENTIONAL_COLLECTION,
    ConventionalRAGPipeline,
    load_chunks_jsonl,
)
from src.retrieval.embeddings import (
    BM25SparseEncoder,
    BgeM3DenseEncoder,
    resolve_torch_device,
    tokenize_scientific_text,
)
from src.retrieval.vector_store import LocalQdrantStore, SearchFilter

FIXTURE_PDF = Path(__file__).resolve().parent / "fixtures" / "synthetic_rcf_paper.pdf"


class _FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


class _FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        )


class _FakeSDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(outcomes))


class _DeterministicTestEncoder:
    """Fast deterministic bag-of-terms dense encoder for offline unit testing."""

    _VOCAB = (
        "ru/c", "pd/c", "ni/al2o3", "monomer", "monomers", "lignin", "oil",
        "klason", "birch", "methanol", "250", "4.0", "mpa", "autoclave",
        "catalyst", "delignification", "propylsyringol", "propylguaiacol",
        "table", "figure", "abstract", "experimental", "conclusions", "yield",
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
        raw = [
            1.0 if (term in toks or term in lower) else 0.05
            for term in self._VOCAB
        ]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    def encode_documents(self, texts: Sequence[str], batch_size: int = 8) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._embed(query)


def test_api_key_placeholder_filtering_and_provider_order(tmp_path: Path) -> None:
    assert is_configured_api_key(None) is False
    assert is_configured_api_key("") is False
    assert is_configured_api_key("your_gemini_free_api_key") is False
    assert is_configured_api_key("REPLACE_ME") is False
    assert is_configured_api_key("<your-key>") is False
    assert is_configured_api_key("AIzaSyREALTESTKEY12345") is True

    settings_empty = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("your_gemini_free_api_key"),
        groq_api_key=SecretStr(""),
        openrouter_api_key=None,
        llm_cache_path=tmp_path / "cache.sqlite",
    )
    assert build_default_providers(settings_empty) == []
    with FreeTierLLMClient(settings=settings_empty) as client:
        with pytest.raises(NoConfiguredProviderError):
            client.generate_text("test prompt")

    settings_full = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("gem-key"),
        groq_api_key=SecretStr("groq-key"),
        openrouter_api_key=SecretStr("or-key"),
        llm_cache_path=tmp_path / "cache2.sqlite",
    )
    assert [p.name for p in build_default_providers(settings_full)] == [
        "gemini",
        "groq",
        "openrouter",
    ]


def test_llm_retry_throttling_fallback_and_sqlite_cache(tmp_path: Path) -> None:
    fake_clock = [100.0]
    sleeps: list[float] = []

    def clock_fn() -> float:
        return fake_clock[0]

    def sleep_fn(seconds: float) -> None:
        sleeps.append(round(seconds, 3))
        fake_clock[0] += seconds

    providers = [
        ProviderConfig(
            name="gemini",
            api_key=SecretStr("g-key"),
            model="gemini-2.5-flash",
            base_url="https://example.invalid/gemini",
        ),
        ProviderConfig(
            name="groq",
            api_key=SecretStr("q-key"),
            model="llama-3.3-70b-versatile",
            base_url="https://example.invalid/groq",
        ),
        ProviderConfig(
            name="openrouter",
            api_key=SecretStr("o-key"),
            model="meta-llama/llama-3.3-70b-instruct:free",
            base_url="https://example.invalid/openrouter",
        ),
    ]
    fakes = {
        "gemini": _FakeSDKClient([_FakeAPIError("bad key", 401)]),
        "groq": _FakeSDKClient(
            [
                _FakeAPIError("rate limit", 429, retry_after="2.5"),
                _FakeAPIError("rate limit again", 429, retry_after="1.0"),
            ]
        ),
        "openrouter": _FakeSDKClient(
            ["Ru/C yielded 44.2 wt% monomers on Klason lignin [p1 | DOI | p.2 | Table 1]."]
        ),
    }

    cache_file = tmp_path / "llm_cache.sqlite"
    settings = Settings(
        _env_file=None,
        llm_requests_per_minute=30,  # 2.0s minimum interval
        llm_max_retries=1,
        llm_cache_path=cache_file,
    )

    with FreeTierLLMClient(
        settings=settings,
        providers=providers,
        cache_path=cache_file,
        client_factory=lambda p, _t: fakes[p.name],
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
    ) as client:
        resp1 = client.generate_text("What was the monomer yield over Ru/C?")
        assert resp1.provider == "openrouter"
        assert resp1.fallback_used is True
        assert resp1.cached is False
        assert resp1.attempts == 4  # 1 (gemini 401) + 2 (groq 429s) + 1 (openrouter ok)
        assert "44.2 wt%" in resp1.content
        assert 2.5 in sleeps  # Retry-After honored
        assert client.cache.count() == 1

    # Reopen client against same SQLite DB: must hit cache with 0 SDK calls!
    with FreeTierLLMClient(
        settings=settings,
        providers=providers,
        cache_path=cache_file,
        client_factory=lambda p, _t: (_ for _ in ()).throw(AssertionError("Should hit cache!")),
    ) as client2:
        resp2 = client2.generate_text("What was the monomer yield over Ru/C?")
        assert resp2.cached is True
        assert resp2.attempts == 0
        assert resp2.provider == "openrouter"
        assert resp2.content == resp1.content


def test_generate_structured_handles_fenced_json(tmp_path: Path) -> None:
    class _Extract(BaseModel):
        catalyst: str
        yield_wt_pct: float
        basis: str

    fake = _FakeSDKClient(
        [
            "```json\n"
            '{"catalyst": "Ru/C", "yield_wt_pct": 44.2, "basis": "wt% on Klason lignin"}\n'
            "```"
        ]
    )
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("g-key"),
        model="gemini-2.5-flash",
        base_url="https://example.invalid/gemini",
    )
    with FreeTierLLMClient(
        settings=Settings(_env_file=None, llm_cache_path=tmp_path / "c.sqlite"),
        providers=[provider],
        client_factory=lambda _p, _t: fake,
    ) as client:
        parsed, resp = client.generate_structured("Extract run R1", _Extract)
        assert parsed.catalyst == "Ru/C"
        assert parsed.yield_wt_pct == 44.2
        assert parsed.basis == "wt% on Klason lignin"
        assert resp.provider == "gemini"
    assert extract_json_object('{"a": 1}') == {"a": 1}


def test_bm25_preserves_chemistry_and_persists(tmp_path: Path) -> None:
    toks = tokenize_scientific_text(
        "5 wt% Ru/C and 10 wt% Ni/Al2O3 cleaved beta-O-4 linkages at 250 °C and 4.0 MPa H2."
    )
    assert "ru/c" in toks
    assert "ni/al2o3" in toks
    assert "beta-o-4" in toks
    assert "wt%" in toks
    assert "250" in toks
    assert "h2" in toks

    corpus = [
        "5 wt% Ru/C gave 44.2 wt% monomers on Klason lignin at 250 °C.",
        "10 wt% Ni/Al2O3 gave 28.4 wt% monomers with propylguaiacol.",
        "Debarked birch sawdust contained 20.4 wt% Klason lignin.",
    ]
    enc = BM25SparseEncoder().fit(corpus)
    state_path = tmp_path / "bm25_state.json"
    enc.save(state_path)
    reloaded = BM25SparseEncoder.load(state_path)

    v1 = enc.encode_query("Ru/C monomers Klason lignin")
    v2 = reloaded.encode_query("Ru/C monomers Klason lignin")
    assert v1 == v2
    assert len(v1.indices) == 4


def test_qdrant_idempotent_upsert_filters_and_hybrid_rrf(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)
    enc = _DeterministicTestEncoder()
    bm25 = BM25SparseEncoder().fit([c.text for c in proc.chunks])

    with LocalQdrantStore(tmp_path / "qdrant_db") as store:
        store.ensure_collection("hybrid_test", dense_dim=enc.embedding_dim, enable_sparse=True)
        dense_vecs = enc.encode_documents([c.text for c in proc.chunks])
        sparse_vecs = bm25.encode_documents([c.text for c in proc.chunks])
        payloads = [
            {
                "chunk_id": c.chunk_id,
                "paper_id": c.paper_id,
                "doi": c.doi,
                "title": c.title,
                "publication_year": c.publication_year,
                "canonical_section": c.canonical_section,
                "section_path": c.section_path,
                "chunk_type": c.chunk_type,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "page_numbers": c.page_numbers,
                "element_ids": c.element_ids,
                "table_ids": c.table_ids,
                "table_labels": c.table_labels,
                "figure_ids": c.figure_ids,
                "figure_labels": c.figure_labels,
                "row_indices": c.row_indices,
                "text": c.text,
                "verbatim_text": c.verbatim_text,
            }
            for c in proc.chunks
        ]
        ids = [c.chunk_id for c in proc.chunks]

        # Double upsert must stay idempotent (no duplicate points)
        store.upsert_points("hybrid_test", ids, dense_vecs, payloads, sparse_vectors=sparse_vecs)
        store.upsert_points("hybrid_test", ids, dense_vecs, payloads, sparse_vectors=sparse_vecs)
        assert store.count("hybrid_test") == len(proc.chunks)

        # Metadata filter restricts strictly to Experimental Methods
        meth_hits = store.search_dense(
            "hybrid_test",
            enc.encode_query("birch sawdust 100 mL autoclave methanol"),
            top_k=5,
            search_filter=SearchFilter(canonical_sections=["Experimental Methods"], year_min=2024),
        )
        assert meth_hits
        assert all(h.canonical_section == "Experimental Methods" for h in meth_hits)

        # Hybrid RRF returns Table 1 top for Ru/C monomer query
        hyb_hits = store.search_hybrid_rrf(
            "hybrid_test",
            enc.encode_query("Ru/C 44.2 monomer yield Table 1"),
            bm25.encode_query("Ru/C 44.2 monomer yield Table 1"),
            top_k=3,
        )
        assert hyb_hits
        assert hyb_hits[0].retrieval_mode == "hybrid_rrf"
        assert any("Ru/C" in h.text and "44.2" in h.text for h in hyb_hits)


def test_conventional_rag_end_to_end_and_cache(tmp_path: Path) -> None:
    parsed = ScientificPDFParser().parse(FIXTURE_PDF, backend="pymupdf")
    proc = preprocess_and_chunk_document(parsed)
    jsonl_path = tmp_path / "conventional_chunks.jsonl"
    jsonl_path.write_text(
        "\n".join(c.model_dump_json() for c in proc.chunks) + "\n", encoding="utf-8"
    )
    loaded = load_chunks_jsonl(jsonl_path)
    assert len(loaded) == len(proc.chunks)

    fake_sdk = _FakeSDKClient(
        [
            "Over 5.0 wt% Ru/C, monomer yield was 44.2 wt% on Klason lignin basis "
            f"[{parsed.metadata.paper_id} | 10.1039/D4GC99999X | p.2 | Table 1]."
        ]
    )
    provider = ProviderConfig(
        name="gemini",
        api_key=SecretStr("g-key"),
        model="gemini-2.5-flash",
        base_url="https://example.invalid/gemini",
    )
    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant_db",
        llm_cache_path=tmp_path / "llm_cache.sqlite",
    )

    with FreeTierLLMClient(
        settings=settings,
        providers=[provider],
        client_factory=lambda _p, _t: fake_sdk,
    ) as llm_client:
        with ConventionalRAGPipeline(
            settings=settings,
            encoder=_DeterministicTestEncoder(),
            llm_client=llm_client,
            collection_name=CONVENTIONAL_COLLECTION,
        ) as rag:
            indexed = rag.index_chunks(loaded, recreate=True)
            assert indexed == len(loaded)

            ans1 = rag.answer("Which catalyst achieved the highest monomer yield and on what basis?", top_k=3)
            assert ans1.llm_provider == "gemini"
            assert ans1.llm_cached is False
            assert ans1.retrieved_chunks
            assert "44.2 wt% on Klason lignin" in ans1.answer
            assert "10.1039/D4GC99999X" in ans1.answer

            # Second identical question hits SQLite cache without consuming quota
            ans2 = rag.answer("Which catalyst achieved the highest monomer yield and on what basis?", top_k=3)
            assert ans2.llm_cached is True
            assert ans2.answer == ans1.answer

    # Defaults check for real BGE-M3 encoder (lazy: no model download during unit test)
    real_enc = BgeM3DenseEncoder()
    assert real_enc.model_name == "BAAI/bge-m3"
    assert resolve_torch_device("auto") in {"cpu", "cuda"}

    # Missing chunks file returns exit code 1 cleanly
    assert build_indexes_main(["--chunks", str(tmp_path / "missing.jsonl")]) == 1
