"""Conventional RAG, Contextual RAG, and citation-enforcing QA engine (Modules 3-5)."""

from src.rag.contextual import (
    CONTEXTUAL_COLLECTION,
    DEFAULT_BM25_STATE_FILENAME,
    DEFAULT_CONTEXTUAL_JSONL_FILENAME,
    ContextualHybridIndexer,
    build_deterministic_context_header,
    build_paper_methods_metadata,
    contextual_chunk_to_payload,
    contextualize_document,
    extract_experimental_tags,
    load_contextual_chunks_jsonl,
    save_contextual_chunks_jsonl,
)
from src.rag.conventional import (
    CONVENTIONAL_COLLECTION,
    ConventionalRAGAnswer,
    ConventionalRAGPipeline,
    format_context_for_prompt,
    load_chunks_jsonl,
)
from src.rag.qa_engine import (
    CitationAudit,
    ClaimVerificationResult,
    ReportedClaim,
    ScientificQAEngine,
    ScientificQAResponse,
    infer_query_filter,
    verify_citations,
)

__all__ = [
    "CONTEXTUAL_COLLECTION",
    "CONVENTIONAL_COLLECTION",
    "CitationAudit",
    "ClaimVerificationResult",
    "ContextualHybridIndexer",
    "ConventionalRAGAnswer",
    "ConventionalRAGPipeline",
    "DEFAULT_BM25_STATE_FILENAME",
    "DEFAULT_CONTEXTUAL_JSONL_FILENAME",
    "ReportedClaim",
    "ScientificQAEngine",
    "ScientificQAResponse",
    "build_deterministic_context_header",
    "build_paper_methods_metadata",
    "contextual_chunk_to_payload",
    "contextualize_document",
    "extract_experimental_tags",
    "format_context_for_prompt",
    "infer_query_filter",
    "load_chunks_jsonl",
    "load_contextual_chunks_jsonl",
    "save_contextual_chunks_jsonl",
    "verify_citations",
]
